use core::net::SocketAddr;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context as _, Result};
use ironrdp_acceptor::{Acceptor, AcceptorResult, CheckedRdpHint, DesktopSize};
use ironrdp_async::Framed;
use ironrdp_cliprdr::backend::ClipboardMessage;
use ironrdp_cliprdr::pdu::{ClipboardPdu, FileContentsRequest, OwnedFileContentsResponse};
use ironrdp_cliprdr::CliprdrServer;
use ironrdp_core::{decode, encode_vec, impl_as_any};
use ironrdp_displaycontrol::pdu::DisplayControlMonitorLayout;
use ironrdp_displaycontrol::server::{DisplayControlHandler, DisplayControlServer};
use ironrdp_pdu::input::fast_path::{FastPathInput, FastPathInputEvent};
use ironrdp_pdu::input::InputEventPdu;
use ironrdp_pdu::mcs::{SendDataIndication, SendDataRequest};
use ironrdp_pdu::rdp::capability_sets::{BitmapCodecs, CapabilitySet, CmdFlags, CodecProperty, GeneralExtraFlags};
pub use ironrdp_pdu::rdp::client_info::Credentials;
use ironrdp_pdu::rdp::headers::{ServerDeactivateAll, ShareControlPdu};
use ironrdp_pdu::x224::X224;
use ironrdp_pdu::{decode_err, mcs, nego, rdp, Action, PduResult};
use ironrdp_svc::{server_encode_svc_messages, ChannelFlags, StaticChannelId, StaticChannelSet, SvcMessage, SvcProcessor};
use ironrdp_tokio::{split_tokio_framed, unsplit_tokio_framed, FramedRead, FramedWrite, TokioFramed};
use rdpsnd::server::{RdpsndServer, RdpsndServerMessage};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot, watch, Mutex};
use tokio::task;
use tokio::time::timeout;
use tokio_rustls::TlsAcceptor;
use tracing::{debug, error, info, trace, warn};
use {ironrdp_dvc as dvc, ironrdp_rdpsnd as rdpsnd};

use crate::admission::{parse_resolution, AcceptedConnection, ConnectionSetup, Transport, HANDSHAKE_TIMEOUT};
use crate::clipboard::CliprdrServerFactory;
use crate::display::{DisplayUpdate, RdpServerDisplay};
use crate::encoder::{UpdateEncoder, UpdateEncoderCodecs};
use crate::gfx::{GfxHandler, GfxState};
use crate::handler::RdpServerInputHandler;
use crate::{builder, SoundServerFactory};

#[derive(Clone)]
pub struct RdpServerOptions {
    pub addr: SocketAddr,
    pub security: RdpServerSecurity,
    pub codecs: BitmapCodecs,
}

impl RdpServerOptions {
    fn has_image_remote_fx(&self) -> bool {
        self.codecs
            .0
            .iter()
            .any(|codec| matches!(codec.property, CodecProperty::ImageRemoteFx(_)))
    }

    fn has_remote_fx(&self) -> bool {
        self.codecs
            .0
            .iter()
            .any(|codec| matches!(codec.property, CodecProperty::RemoteFx(_)))
    }

    #[cfg(feature = "qoi")]
    fn has_qoi(&self) -> bool {
        self.codecs
            .0
            .iter()
            .any(|codec| matches!(codec.property, CodecProperty::Qoi))
    }

    #[cfg(feature = "qoiz")]
    fn has_qoiz(&self) -> bool {
        self.codecs
            .0
            .iter()
            .any(|codec| matches!(codec.property, CodecProperty::QoiZ))
    }
}

#[derive(Clone)]
pub enum RdpServerSecurity {
    None,
    Tls(TlsAcceptor),
    /// Used for both hybrid + hybrid-ex.
    Hybrid((TlsAcceptor, Vec<u8>)),
}

impl RdpServerSecurity {
    pub fn flag(&self) -> nego::SecurityProtocol {
        match self {
            RdpServerSecurity::None => nego::SecurityProtocol::empty(),
            RdpServerSecurity::Tls(_) => nego::SecurityProtocol::SSL,
            // Advertise HYBRID + HYBRID_EX + SSL so the acceptor can negotiate
            // down to TLS-only if the client doesn't support NLA
            RdpServerSecurity::Hybrid(_) => {
                nego::SecurityProtocol::HYBRID
                    | nego::SecurityProtocol::HYBRID_EX
                    | nego::SecurityProtocol::SSL
            }
        }
    }
}

struct AInputHandler {
    handler: Arc<Mutex<Box<dyn RdpServerInputHandler>>>,
}

impl_as_any!(AInputHandler);

impl dvc::DvcProcessor for AInputHandler {
    fn channel_name(&self) -> &str {
        ironrdp_ainput::CHANNEL_NAME
    }

    fn start(&mut self, _channel_id: u32) -> PduResult<Vec<dvc::DvcMessage>> {
        use ironrdp_ainput::{ServerPdu, VersionPdu};

        let pdu = ServerPdu::Version(VersionPdu::default());

        Ok(vec![Box::new(pdu)])
    }

    fn close(&mut self, _channel_id: u32) {}

    fn process(&mut self, _channel_id: u32, payload: &[u8]) -> PduResult<Vec<dvc::DvcMessage>> {
        use ironrdp_ainput::ClientPdu;

        match decode(payload).map_err(|e| decode_err!(e))? {
            ClientPdu::Mouse(pdu) => {
                let handler = Arc::clone(&self.handler);
                task::spawn_blocking(move || {
                    handler.blocking_lock().mouse(pdu.into());
                });
            }
        }

        Ok(Vec::new())
    }
}

impl dvc::DvcServerProcessor for AInputHandler {}

struct DisplayControlBackend {
    layouts: watch::Sender<Option<DisplayControlMonitorLayout>>,
}

impl DisplayControlHandler for DisplayControlBackend {
    fn monitor_layout(&self, layout: DisplayControlMonitorLayout) {
        let primary_size = layout.monitors().iter()
            .find(|monitor| monitor.is_primary())
            .map(|monitor| monitor.dimensions());
        debug!(
            target: "ironrdp_server::display_control",
            monitors = layout.monitors().len(), ?primary_size,
            "Received Display Control monitor layout"
        );
        self.layouts.send_replace(Some(layout));
    }
}

/// RDP Server
///
/// A server is created to listen for connections.
/// After the connection sequence is finalized using the provided security mechanism, the server can:
///  - receive display updates from a [`RdpServerDisplay`] and forward them to the client
///  - receive input events from a client and forward them to an [`RdpServerInputHandler`]
///
/// # Example
///
/// ```
/// use ironrdp_server::{RdpServer, RdpServerInputHandler, RdpServerDisplay, RdpServerDisplayUpdates};
///
///# use anyhow::Result;
///# use ironrdp_server::{DisplayUpdate, DesktopSize, KeyboardEvent, MouseEvent};
///# use tokio_rustls::TlsAcceptor;
///# struct NoopInputHandler;
///# impl RdpServerInputHandler for NoopInputHandler {
///#     fn keyboard(&mut self, _: KeyboardEvent) {}
///#     fn mouse(&mut self, _: MouseEvent) {}
///# }
///# struct NoopDisplay;
///# #[async_trait::async_trait]
///# impl RdpServerDisplay for NoopDisplay {
///#     async fn size(&mut self) -> DesktopSize {
///#         todo!()
///#     }
///#     async fn updates(&mut self) -> Result<Box<dyn RdpServerDisplayUpdates>> {
///#         todo!()
///#     }
///# }
///# async fn stub() -> Result<()> {
/// fn make_tls_acceptor() -> TlsAcceptor {
///    /* snip */
///#    todo!()
/// }
///
/// fn make_input_handler() -> impl RdpServerInputHandler {
///    /* snip */
///#    NoopInputHandler
/// }
///
/// fn make_display_handler() -> impl RdpServerDisplay {
///    /* snip */
///#    NoopDisplay
/// }
///
/// let tls_acceptor = make_tls_acceptor();
/// let input_handler = make_input_handler();
/// let display_handler = make_display_handler();
///
/// let mut server = RdpServer::builder()
///     .with_addr(([127, 0, 0, 1], 3389))
///     .with_tls(tls_acceptor)
///     .with_input_handler(input_handler)
///     .with_display_handler(display_handler)
///     .build();
///
/// server.run().await;
/// Ok(())
///# }
/// ```
pub struct RdpServer {
    opts: RdpServerOptions,
    // FIXME: replace with a channel and poll/process the handler?
    handler: Arc<Mutex<Box<dyn RdpServerInputHandler>>>,
    display: Arc<Mutex<Box<dyn RdpServerDisplay>>>,
    static_channels: StaticChannelSet,
    sound_factory: Option<Box<dyn SoundServerFactory>>,
    cliprdr_factory: Option<Box<dyn CliprdrServerFactory>>,
    ev_sender: mpsc::UnboundedSender<ServerEvent>,
    ev_receiver: Arc<Mutex<mpsc::UnboundedReceiver<ServerEvent>>>,
    creds: Rc<RefCell<Option<Credentials>>>,
    local_addr: Option<SocketAddr>,
    gfx_state: Arc<std::sync::Mutex<GfxState>>,
    gfx_enabled: bool,
}

#[derive(Debug)]
pub enum ServerEvent {
    Quit(String),
    Clipboard(ClipboardMessage),
    ClipboardFileContents(OwnedFileContentsResponse),
    ClipboardFileContentsRequest(FileContentsRequest),
    Rdpsnd(RdpsndServerMessage),
    SetCredentials(Credentials),
    GetLocalAddr(oneshot::Sender<Option<SocketAddr>>),
}

pub trait ServerEventSender {
    fn set_sender(&mut self, sender: mpsc::UnboundedSender<ServerEvent>);
}

impl ServerEvent {
    pub fn create_channel() -> (mpsc::UnboundedSender<Self>, mpsc::UnboundedReceiver<Self>) {
        mpsc::unbounded_channel()
    }
}

#[derive(Debug, PartialEq)]
enum RunState {
    Continue,
    Disconnect,
    DeactivationReactivation { desktop_size: DesktopSize },
}

impl RdpServer {
    pub fn new(
        opts: RdpServerOptions,
        handler: Box<dyn RdpServerInputHandler>,
        display: Box<dyn RdpServerDisplay>,
        mut sound_factory: Option<Box<dyn SoundServerFactory>>,
        mut cliprdr_factory: Option<Box<dyn CliprdrServerFactory>>,
    ) -> Self {
        let (ev_sender, ev_receiver) = ServerEvent::create_channel();
        if let Some(cliprdr) = cliprdr_factory.as_mut() {
            cliprdr.set_sender(ev_sender.clone());
        }
        if let Some(snd) = sound_factory.as_mut() {
            snd.set_sender(ev_sender.clone());
        }
        Self {
            opts,
            handler: Arc::new(Mutex::new(handler)),
            display: Arc::new(Mutex::new(display)),
            static_channels: StaticChannelSet::new(),
            sound_factory,
            cliprdr_factory,
            ev_sender,
            ev_receiver: Arc::new(Mutex::new(ev_receiver)),
            creds: Rc::new(RefCell::new(None)),
            local_addr: None,
            gfx_state: Arc::new(std::sync::Mutex::new(GfxState::new(0, 0, false))),
            gfx_enabled: true,
        }
    }

    /// Set the GFX state (call before run() to share state with display)
    pub fn set_gfx_state(&mut self, state: Arc<std::sync::Mutex<GfxState>>) {
        self.gfx_state = state;
    }

    /// Get a reference to the GFX state
    pub fn gfx_state(&self) -> &Arc<std::sync::Mutex<GfxState>> {
        &self.gfx_state
    }

    /// Enable or disable GFX H.264 channel
    pub fn set_gfx_enabled(&mut self, enabled: bool) {
        self.gfx_enabled = enabled;
    }

    pub fn builder() -> builder::RdpServerBuilder<builder::WantsAddr> {
        builder::RdpServerBuilder::new()
    }

    pub fn event_sender(&self) -> &mpsc::UnboundedSender<ServerEvent> {
        &self.ev_sender
    }

    fn attach_channels(
        &self,
        channels: &mut StaticChannelSet,
    ) -> watch::Receiver<Option<DisplayControlMonitorLayout>> {
        if channels.get_channel_id_by_type::<CliprdrServer>().is_some() {
            if let Some(factory) = self.cliprdr_factory.as_deref() {
                channels.insert(CliprdrServer::new(factory.build_cliprdr_backend()));
            }
        }
        if channels.get_channel_id_by_type::<RdpsndServer>().is_some() {
            if let Some(factory) = self.sound_factory.as_deref() {
                channels.insert(RdpsndServer::new(factory.build_backend()));
            }
        }

        let (layout_sender, layouts) = watch::channel(None);
        let dcs_backend = DisplayControlBackend { layouts: layout_sender };
        let mut dvc = dvc::DrdynvcServer::new()
            .with_dynamic_channel(AInputHandler {
                handler: Arc::clone(&self.handler),
            })
            .with_dynamic_channel(DisplayControlServer::new(Box::new(dcs_backend)));
        if self.gfx_enabled {
            dvc = dvc.with_dynamic_channel(GfxHandler::new(Arc::clone(&self.gfx_state)));
        }
        debug!(target: "ironrdp_server::display_control", channels = ?dvc, "Dynamic channels configured");
        channels.insert(dvc);
        layouts
    }

    fn connection_setup(&self) -> ConnectionSetup {
        ConnectionSetup {
            opts: self.opts.clone(),
            display: Arc::clone(&self.display),
            gfx_state: Arc::clone(&self.gfx_state),
            credentials: Rc::clone(&self.creds),
            clipboard: self.cliprdr_factory.is_some(),
            sound: self.sound_factory.is_some(),
        }
    }

    pub async fn run_connection(&mut self, stream: TcpStream) -> Result<()> {
        let peer = stream.peer_addr()?;
        let connection = self.connection_setup().handshake(stream, peer).await?;
        let result = self.run_accepted_connection(connection).await;
        self.static_channels = StaticChannelSet::new();
        result
    }

    async fn run_accepted_connection(&mut self, connection: AcceptedConnection) -> Result<()> {
        let AcceptedConnection { transport, acceptor, mut result, peer, resolution, .. } = connection;

        // The old session has ended before any shared desktop state or backend is changed.
        {
            let mut gfx = self.gfx_state.lock().unwrap();
            gfx.reset_session();
            gfx.peer_addr = Some(peer.ip());
            if gfx.resolution == resolution {
                gfx.resolution = None;
            }
        }
        if let Some(size) = resolution.as_deref().and_then(parse_resolution) {
            info!(width = size.width, height = size.height, "Applying hot-updated resolution for new connection");
            self.display.lock().await.set_size(size.width, size.height);
        } else {
            self.display.lock().await.reset_session_size();
        }

        let mut layouts = self.attach_channels(&mut result.static_channels);
        info!(%peer, "Starting authenticated RDP session");
        match transport {
            Transport::Plain(framed) => {
                self.run_session(framed, acceptor, result, &mut layouts).await?;
            }
            Transport::Tls(framed) => {
                let framed = self.run_session(framed, acceptor, result, &mut layouts).await?;
                let (mut stream, _) = framed.into_inner();
                let _ = timeout(std::time::Duration::from_secs(1), stream.shutdown()).await;
            }
        }
        Ok(())
    }

    pub async fn run(&mut self) -> Result<()> {
        let listener = TcpListener::bind(self.opts.addr).await?;
        let local_addr = listener.local_addr()?;
        debug!(%local_addr, "Listening for connections");
        self.local_addr = Some(local_addr);

        let setup = self.connection_setup();
        let (accepted, mut incoming) = mpsc::channel(1);
        tokio::select! {
            result = setup.accept_connections(listener, accepted) => result,
            () = self.serve_connections(&mut incoming) => Ok(()),
        }
    }

    async fn serve_connections(&mut self, incoming: &mut mpsc::Receiver<AcceptedConnection>) {
        let events = Arc::clone(&self.ev_receiver);
        let credentials = Rc::clone(&self.creds);
        let mut next = None;
        loop {
            let candidate = match next.take() {
                Some(candidate) => candidate,
                None => {
                    tokio::select! {
                        candidate = next_authenticated(incoming, &credentials) => {
                            let Some(candidate) = candidate else { return; };
                            candidate
                        }
                        event = async { events.lock().await.recv().await } => {
                            let Some(event) = event else { return; };
                            if !self.handle_idle_event(event) {
                                return;
                            }
                            continue;
                        }
                    }
                }
            };

            let previous = candidate.peer;
            next = tokio::select! {
                replacement = next_authenticated(incoming, &credentials) => {
                    let Some(replacement) = replacement else { return; };
                    info!(%previous, replacement = %replacement.peer, "Authenticated connection replacing active RDP session");
                    Some(replacement)
                }
                result = self.run_accepted_connection(candidate) => {
                    if let Err(error) = result {
                        warn!(%previous, error = %format_args!("{error:#}"), "RDP session ended");
                    }
                    None
                }
            };
            self.static_channels = StaticChannelSet::new();

            // Audio and clipboard messages queued by the old backends belong to that session.
            let mut queued = events.lock().await;
            while let Ok(event) = queued.try_recv() {
                if !self.handle_idle_event(event) {
                    return;
                }
            }
            if next.as_ref().is_some_and(|connection| connection.credentials != *credentials.borrow()) {
                next = None;
            }
            if next.is_none() {
                info!("Ready for next connection");
            }
        }
    }

    fn handle_idle_event(&mut self, event: ServerEvent) -> bool {
        match event {
            ServerEvent::Quit(reason) => {
                debug!(%reason, "Got quit event");
                return false;
            }
            ServerEvent::GetLocalAddr(tx) => {
                let _ = tx.send(self.local_addr);
            }
            ServerEvent::SetCredentials(creds) => self.set_credentials(Some(creds)),
            _ => {}
        }
        true
    }

    pub fn get_svc_processor<T: SvcProcessor + 'static>(&mut self) -> Option<&mut T> {
        self.static_channels
            .get_by_type_mut::<T>()
            .and_then(|svc| svc.channel_processor_downcast_mut())
    }

    pub fn get_channel_id_by_type<T: SvcProcessor + 'static>(&self) -> Option<StaticChannelId> {
        self.static_channels.get_channel_id_by_type::<T>()
    }

    async fn dispatch_pdu(
        &mut self,
        action: Action,
        bytes: bytes::Bytes,
        writer: &mut impl FramedWrite,
        io_channel_id: u16,
        user_channel_id: u16,
    ) -> Result<RunState> {
        match action {
            Action::FastPath => {
                let input = decode(&bytes)?;
                self.handle_fastpath(input).await;
            }

            Action::X224 => {
                if self
                    .handle_x224(writer, io_channel_id, user_channel_id, &bytes)
                    .await
                    .context("X224 input error")?
                {
                    debug!("Got disconnect request");
                    return Ok(RunState::Disconnect);
                }
            }
        }

        Ok(RunState::Continue)
    }

    async fn dispatch_display_update(
        update: DisplayUpdate,
        writer: &mut impl FramedWrite,
        user_channel_id: u16,
        io_channel_id: u16,
        buffer: &mut Vec<u8>,
        mut encoder: UpdateEncoder,
        gfx_state: &Arc<std::sync::Mutex<GfxState>>,
        drdynvc_channel_id: Option<StaticChannelId>,
    ) -> Result<(RunState, UpdateEncoder)> {
        if let DisplayUpdate::Resize(desktop_size) = update {
            debug!(?desktop_size, "Display resize");
            encoder.set_desktop_size(desktop_size);
            deactivate_all(io_channel_id, user_channel_id, writer).await?;
            return Ok((RunState::DeactivationReactivation { desktop_size }, encoder));
        }

        // Handle GFX frames through the DVC channel
        if let DisplayUpdate::GfxFrame(ref gfx_frame) = update {
            let mut state = gfx_state.lock().unwrap();
            if state.is_ready() {
                if let Some(drdynvc_id) = drdynvc_channel_id {
                    let channel_id = state.channel_id.unwrap();
                    // All frame PDUs combined into a single ZGFX-wrapped buffer
                    let pdu_data = match GfxHandler::create_frame_pdu(&mut state, gfx_frame) {
                        Ok(data) => data,
                        Err(e) => {
                            drop(state);
                            // Client negotiated GFX without AVC420: the display layer should be
                            // sending GfxUncompressed instead. Warn once per ~5 s, drop the frame.
                            static LAST_WARN: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
                            let mut last = LAST_WARN.lock().unwrap();
                            if last.is_none_or(|t| t.elapsed() >= core::time::Duration::from_secs(5)) {
                                warn!("Dropping GfxFrame: {e}");
                                *last = Some(std::time::Instant::now());
                            }
                            return Ok((RunState::Continue, encoder));
                        }
                    };
                    drop(state); // release lock before async

                    // Send as a single DVC message (auto-fragmented by encode_dvc_messages)
                    let dvc_messages: Vec<dvc::DvcMessage> = vec![Box::new(crate::gfx::RawGfxPdu(pdu_data))];
                    let svc_messages = dvc::encode_dvc_messages(
                        channel_id,
                        dvc_messages,
                        ChannelFlags::SHOW_PROTOCOL,
                    ).context("Failed to encode DVC messages")?;

                    let data = server_encode_svc_messages(
                        svc_messages,
                        drdynvc_id,
                        user_channel_id,
                    )?;
                    writer.write_all(&data).await
                        .context("failed to write GFX frame")?;

                    return Ok((RunState::Continue, encoder));
                }
            } else {
                drop(state);
                // GFX not ready yet, fall through to bitmap encoding
                trace!("GFX not ready, falling back to bitmap path");
            }
        }

        // Handle GFX uncompressed dirty rect updates through the DVC channel
        if let DisplayUpdate::GfxUncompressed(ref uncompressed) = update {
            let mut state = gfx_state.lock().unwrap();
            if state.is_ready() {
                if let Some(drdynvc_id) = drdynvc_channel_id {
                    let channel_id = state.channel_id.unwrap();
                    let pdu_data = GfxHandler::create_uncompressed_pdu(&mut state, uncompressed);
                    drop(state);

                    let dvc_messages: Vec<dvc::DvcMessage> = vec![Box::new(crate::gfx::RawGfxPdu(pdu_data))];
                    let svc_messages = dvc::encode_dvc_messages(
                        channel_id,
                        dvc_messages,
                        ChannelFlags::SHOW_PROTOCOL,
                    ).context("Failed to encode DVC messages")?;

                    let data = server_encode_svc_messages(
                        svc_messages,
                        drdynvc_id,
                        user_channel_id,
                    )?;
                    writer.write_all(&data).await
                        .context("failed to write GFX uncompressed frame")?;

                    return Ok((RunState::Continue, encoder));
                }
            } else {
                drop(state);
                trace!("GFX not ready for uncompressed, falling back to bitmap path");
            }
        }

        let mut encoder_iter = encoder.update(update);
        loop {
            let Some(fragmenter) = encoder_iter.next().await else {
                break;
            };

            let mut fragmenter = fragmenter.context("error while encoding")?;
            if fragmenter.size_hint() > buffer.len() {
                buffer.resize(fragmenter.size_hint(), 0);
            }

            while let Some(len) = fragmenter.next(buffer) {
                writer
                    .write_all(&buffer[..len])
                    .await
                    .context("failed to write display update")?;
            }
        }

        Ok((RunState::Continue, encoder))
    }

    async fn dispatch_server_events(
        &mut self,
        events: &mut Vec<ServerEvent>,
        writer: &mut impl FramedWrite,
        user_channel_id: u16,
    ) -> Result<RunState> {
        // Avoid wave message queuing up and causing extra delays.
        // This is a naive solution, better solutions should compute the actual delay, add IO priority, encode audio, use UDP etc.
        // 4 frames should roughly corresponds to hundreds of ms in regular setups.
        let mut wave_limit = 4;
        for event in events.drain(..) {
            trace!(?event, "Dispatching");
            match event {
                ServerEvent::Quit(reason) => {
                    debug!("Got quit event: {reason}");
                    return Ok(RunState::Disconnect);
                }
                ServerEvent::GetLocalAddr(tx) => {
                    let _ = tx.send(self.local_addr);
                }
                ServerEvent::SetCredentials(creds) => {
                    self.set_credentials(Some(creds));
                }
                ServerEvent::Rdpsnd(s) => {
                    let Some(rdpsnd) = self.get_svc_processor::<RdpsndServer>() else {
                        warn!("No rdpsnd channel, dropping event");
                        continue;
                    };
                    let msgs = match s {
                        RdpsndServerMessage::Wave(data, ts) => {
                            if wave_limit == 0 {
                                debug!("Dropping wave");
                                continue;
                            }
                            wave_limit -= 1;
                            match rdpsnd.wave(data, ts) {
                                Ok(msgs) => msgs,
                                Err(e) => {
                                    // Wave before handshake complete — drop silently
                                    debug!("Dropping wave: {e}");
                                    continue;
                                }
                            }
                        }
                        RdpsndServerMessage::SetVolume { left, right } => {
                            rdpsnd.set_volume(left, right).context("failed to send rdpsnd event")?
                        }
                        RdpsndServerMessage::Close => {
                            rdpsnd.close().context("failed to send rdpsnd event")?
                        }
                        RdpsndServerMessage::Error(error) => {
                            error!(?error, "Handling rdpsnd event");
                            continue;
                        }
                    };
                    let channel_id = self
                        .get_channel_id_by_type::<RdpsndServer>()
                        .ok_or_else(|| anyhow!("SVC channel not found"))?;
                    let data = server_encode_svc_messages(msgs.into(), channel_id, user_channel_id)?;
                    writer.write_all(&data).await?;
                }
                ServerEvent::Clipboard(c) => {
                    let Some(cliprdr) = self.get_svc_processor::<CliprdrServer>() else {
                        warn!("No clipboard channel, dropping event");
                        continue;
                    };
                    let msgs = match c {
                        ClipboardMessage::SendInitiateCopy(formats) => cliprdr.initiate_copy(&formats),
                        ClipboardMessage::SendFormatData(data) => cliprdr.submit_format_data(data),
                        ClipboardMessage::SendInitiatePaste(format) => cliprdr.initiate_paste(format),
                        ClipboardMessage::Error(error) => {
                            error!(?error, "Handling clipboard event");
                            continue;
                        }
                    }
                    .context("failed to send clipboard event")?;
                    let channel_id = self
                        .get_channel_id_by_type::<CliprdrServer>()
                        .ok_or_else(|| anyhow!("SVC channel not found"))?;
                    let data = server_encode_svc_messages(msgs.into(), channel_id, user_channel_id)?;
                    writer.write_all(&data).await?;
                }
                ServerEvent::ClipboardFileContents(response) => {
                    let Some(cliprdr) = self.get_svc_processor::<CliprdrServer>() else {
                        warn!("No clipboard channel, dropping file contents response");
                        continue;
                    };
                    let msgs = cliprdr
                        .submit_file_contents(response)
                        .context("failed to submit file contents")?;
                    let channel_id = self
                        .get_channel_id_by_type::<CliprdrServer>()
                        .ok_or_else(|| anyhow!("SVC channel not found"))?;
                    let data = server_encode_svc_messages(msgs.into(), channel_id, user_channel_id)?;
                    writer.write_all(&data).await?;
                }
                ServerEvent::ClipboardFileContentsRequest(request) => {
                    let channel_id = self
                        .get_channel_id_by_type::<CliprdrServer>()
                        .ok_or_else(|| anyhow!("SVC channel not found"))?;
                    let pdu = ClipboardPdu::FileContentsRequest(request);
                    let svc_msg = encode_cliprdr_pdu(pdu);
                    let data = server_encode_svc_messages(
                        vec![svc_msg],
                        channel_id,
                        user_channel_id,
                    )?;
                    writer.write_all(&data).await?;
                }
            }
        }

        Ok(RunState::Continue)
    }

    async fn client_loop<R, W>(
        &mut self,
        reader: &mut Framed<R>,
        writer: &mut Framed<W>,
        io_channel_id: u16,
        user_channel_id: u16,
        mut encoder: UpdateEncoder,
        layouts: &mut watch::Receiver<Option<DisplayControlMonitorLayout>>,
    ) -> Result<RunState>
    where
        R: FramedRead,
        W: FramedWrite,
    {
        debug!("Starting client loop");
        let mut display_updates = self.display.lock().await.updates().await?;
        let mut writer = SharedWriter::new(writer);
        let mut display_writer = writer.clone();
        let mut event_writer = writer.clone();
        let mut resize_writer = writer.clone();
        let ev_receiver = Arc::clone(&self.ev_receiver);
        let gfx_state = Arc::clone(&self.gfx_state);

        let display = Arc::clone(&self.display);

        // Get DRDYNVC channel ID for sending GFX frames
        let drdynvc_channel_id = self.get_channel_id_by_type::<dvc::DrdynvcServer>();

        let s = Rc::new(Mutex::new(self));

        let this = Rc::clone(&s);
        let dispatch_pdu = async move {
            loop {
                let bytes = reader.read_by_hint(&CheckedRdpHint::Any).await?;
                let action = Action::from_fp_output_header(bytes[0])
                    .map_err(|action| anyhow!("invalid RDP action: {action}"))?;
                let mut this = this.lock().await;
                match this
                    .dispatch_pdu(action, bytes, &mut writer, io_channel_id, user_channel_id)
                    .await?
                {
                    RunState::Continue => continue,
                    state => break Ok(state),
                }
            }
        };

        let dispatch_display = async move {
            let mut buffer = vec![0u8; 4096];

            loop {
                match display_updates.next_update().await {
                    Ok(Some(update)) => {
                        match Self::dispatch_display_update(
                            update,
                            &mut display_writer,
                            user_channel_id,
                            io_channel_id,
                            &mut buffer,
                            encoder,
                            &gfx_state,
                            drdynvc_channel_id,
                        )
                        .await?
                        {
                            (RunState::Continue, enc) => {
                                encoder = enc;
                                continue;
                            }
                            (state, _) => {
                                break Ok(state);
                            }
                        }
                    }
                    Ok(None) => {
                        break Ok(RunState::Disconnect);
                    }
                    Err(error) => {
                        warn!(error = format!("{error:#}"), "next_updated failed");
                    }
                }
            }
        };

        let this = Rc::clone(&s);
        let mut ev_receiver = ev_receiver.lock().await;
        let dispatch_events = async move {
            let mut events = Vec::with_capacity(100);
            loop {
                let nevents = ev_receiver.recv_many(&mut events, 100).await;
                if nevents == 0 {
                    debug!("No sever events.. stopping");
                    break Ok(RunState::Disconnect);
                }
                while let Ok(ev) = ev_receiver.try_recv() {
                    events.push(ev);
                }
                let mut this = this.lock().await;
                match this
                    .dispatch_server_events(&mut events, &mut event_writer, user_channel_id)
                    .await?
                {
                    RunState::Continue => continue,
                    state => break Ok(state),
                }
            }
        };

        let dispatch_resize = async move {
            let desktop_size = next_desktop_resize(layouts, &display).await;
            info!(width = desktop_size.width, height = desktop_size.height, "Reactivating RDP session for display resize");
            deactivate_all(io_channel_id, user_channel_id, &mut resize_writer).await?;
            Ok(RunState::DeactivationReactivation { desktop_size })
        };

        let state = tokio::select!(
            state = dispatch_pdu => state,
            state = dispatch_display => state,
            state = dispatch_events => state,
            state = dispatch_resize => state,
        );

        debug!("End of client loop: {state:?}");
        state
    }

    async fn client_accepted<R, W>(
        &mut self,
        reader: &mut Framed<R>,
        writer: &mut Framed<W>,
        result: AcceptorResult,
        layouts: &mut watch::Receiver<Option<DisplayControlMonitorLayout>>,
    ) -> Result<RunState>
    where
        R: FramedRead,
        W: FramedWrite,
    {
        debug!("Client accepted");

        if !result.input_events.is_empty() {
            debug!("Handling input event backlog from acceptor sequence");
            self.handle_input_backlog(
                writer,
                result.io_channel_id,
                result.user_channel_id,
                result.input_events,
            )
            .await?;
        }

        self.static_channels = result.static_channels;
        if !result.reactivation {
            let named_notification = result
                .client_info_flags
                .contains(rdp::client_info::ClientInfoFlags::LOGON_NOTIFY);
            let long_credentials = result.capabilities.iter().any(|cap| {
                matches!(cap, CapabilitySet::General(general)
                    if general.extra_flags.contains(GeneralExtraFlags::LONG_CREDENTIALS_SUPPORTED))
            });
            let logon = logon_notification(self.creds.borrow().as_ref(), named_notification, long_credentials);
            let info_type = logon.info_type;
            let pdu = rdp::headers::ShareControlHeader {
                share_id: 0,
                pdu_source: result.user_channel_id,
                share_control_pdu: ShareControlPdu::Data(rdp::headers::ShareDataHeader {
                    share_data_pdu: rdp::headers::ShareDataPdu::SaveSessionInfo(logon),
                    stream_priority: rdp::headers::StreamPriority::Medium,
                    compression_flags: rdp::headers::CompressionFlags::empty(),
                    compression_type: rdp::client_info::CompressionType::K8,
                }),
            };
            let message = X224(SendDataIndication {
                initiator_id: result.user_channel_id,
                channel_id: result.io_channel_id,
                user_data: encode_vec(&pdu)?.into(),
            });
            writer.write_all(&encode_vec(&message)?).await.context("send RDP logon notification")?;
            info!(?info_type, "Sent RDP logon notification (Save Session Info PDU)");

            for (_type_id, channel, channel_id) in self.static_channels.iter_mut() {
                debug!(?channel, ?channel_id, "Start");
                let Some(channel_id) = channel_id else {
                    continue;
                };
                let svc_responses = channel.start()?;
                let response = server_encode_svc_messages(svc_responses, channel_id, result.user_channel_id)?;
                writer.write_all(&response).await?;
            }
        }

        let mut update_codecs = UpdateEncoderCodecs::new();
        let mut surface_flags = CmdFlags::empty();
        // Deactivate-Reactivate re-runs this without `reset_session`: a client that no longer
        // advertises LargePointer must drop back to 32x32.
        self.gfx_state.lock().unwrap().max_pointer_size = 32;
        for c in result.capabilities {
            match c {
                CapabilitySet::General(c) => {
                    let fastpath = c.extra_flags.contains(GeneralExtraFlags::FASTPATH_OUTPUT_SUPPORTED);
                    if !fastpath {
                        bail!("Fastpath output not supported!");
                    }
                }
                CapabilitySet::Bitmap(b) if !result.reactivation => {
                    let client_size = DesktopSize {
                        width: b.desktop_width,
                        height: b.desktop_height,
                    };
                    let display_size = self.display.lock().await.size().await;

                    if client_size.width != display_size.width || client_size.height != display_size.height {
                        info!(
                            client_w = client_size.width, client_h = client_size.height,
                            server_w = display_size.width, server_h = display_size.height,
                            "Client requested different resolution"
                        );
                        // Adopt client resolution via request_resize
                        self.display.lock().await.request_resize(
                            client_size.width, client_size.height,
                        );
                    }
                }
                CapabilitySet::SurfaceCommands(c) => {
                    surface_flags = c.flags;
                }
                // Without this capset the client only takes 32x32 pointers (MS-RDPBCGR 2.2.7.2.7).
                CapabilitySet::LargePointer(lp) => {
                    self.gfx_state.lock().unwrap().set_large_pointer(lp.flags);
                }
                CapabilitySet::BitmapCodecs(BitmapCodecs(codecs)) => {
                    for codec in codecs {
                        match codec.property {
                            // FIXME: The encoder operates in image mode only.
                            //
                            // See [MS-RDPRFX] 3.1.1.1 "State Machine" for
                            // implementation of the video mode. which allows to
                            // skip sending Header for each image.
                            //
                            // We should distinguish parameters for both modes,
                            // and somehow choose the "best", instead of picking
                            // the last parsed here.
                            CodecProperty::RemoteFx(rdp::capability_sets::RemoteFxContainer::ClientContainer(c))
                                if self.opts.has_remote_fx() =>
                            {
                                for caps in c.caps_data.0 .0 {
                                    update_codecs.set_remotefx(Some((caps.entropy_bits, codec.id)));
                                }
                            }
                            CodecProperty::ImageRemoteFx(rdp::capability_sets::RemoteFxContainer::ClientContainer(
                                c,
                            )) if self.opts.has_image_remote_fx() => {
                                for caps in c.caps_data.0 .0 {
                                    update_codecs.set_remotefx(Some((caps.entropy_bits, codec.id)));
                                }
                            }
                            CodecProperty::NsCodec(_) => (),
                            #[cfg(feature = "qoi")]
                            CodecProperty::Qoi if self.opts.has_qoi() => {
                                update_codecs.set_qoi(Some(codec.id));
                            }
                            #[cfg(feature = "qoiz")]
                            CodecProperty::QoiZ if self.opts.has_qoiz() => {
                                update_codecs.set_qoiz(Some(codec.id));
                            }
                            _ => (),
                        }
                    }
                }
                _ => {}
            }
        }

        let desktop_size = self.display.lock().await.size().await;
        let encoder = UpdateEncoder::new(desktop_size, surface_flags, update_codecs)
            .context("failed to initialize update encoder")?;

        let state = self
            .client_loop(reader, writer, result.io_channel_id, result.user_channel_id, encoder, layouts)
            .await
            .context("client loop failure")?;

        Ok(state)
    }

    async fn handle_input_backlog(
        &mut self,
        writer: &mut impl FramedWrite,
        io_channel_id: u16,
        user_channel_id: u16,
        frames: Vec<Vec<u8>>,
    ) -> Result<()> {
        for frame in frames {
            match Action::from_fp_output_header(frame[0]) {
                Ok(Action::FastPath) => {
                    let input = decode(&frame)?;
                    self.handle_fastpath(input).await;
                }

                Ok(Action::X224) => {
                    let _ = self.handle_x224(writer, io_channel_id, user_channel_id, &frame).await;
                }

                // the frame here is always valid, because otherwise it would
                // have failed during the acceptor loop
                Err(_) => unreachable!(),
            }
        }

        Ok(())
    }

    async fn handle_fastpath(&mut self, input: FastPathInput) {
        for event in input.input_events().iter().copied() {
            let mut handler = self.handler.lock().await;
            match event {
                FastPathInputEvent::KeyboardEvent(flags, key) => {
                    handler.keyboard((key, flags).into());
                }

                FastPathInputEvent::UnicodeKeyboardEvent(flags, key) => {
                    handler.keyboard((key, flags).into());
                }

                FastPathInputEvent::SyncEvent(flags) => {
                    handler.keyboard(flags.into());
                }

                FastPathInputEvent::MouseEvent(mouse) => {
                    handler.mouse(mouse.into());
                }

                FastPathInputEvent::MouseEventEx(mouse) => {
                    handler.mouse(mouse.into());
                }

                FastPathInputEvent::MouseEventRel(mouse) => {
                    handler.mouse(mouse.into());
                }

                FastPathInputEvent::QoeEvent(quality) => {
                    warn!("Received QoE: {}", quality);
                }
            }
        }
    }

    async fn handle_io_channel_data(&mut self, data: SendDataRequest<'_>) -> Result<bool> {
        let control: rdp::headers::ShareControlHeader = decode(data.user_data.as_ref())?;

        match control.share_control_pdu {
            ShareControlPdu::Data(header) => match header.share_data_pdu {
                rdp::headers::ShareDataPdu::Input(pdu) => {
                    self.handle_input_event(pdu).await;
                }

                rdp::headers::ShareDataPdu::ShutdownRequest => {
                    return Ok(true);
                }

                // allowDisplayUpdates == SUPPRESS_DISPLAY_UPDATES carries no desktopRect.
                rdp::headers::ShareDataPdu::SuppressOutput(pdu) => {
                    let suppressed = pdu.desktop_rect.is_none();
                    let mut gs = self.gfx_state.lock().unwrap();
                    gs.output_suppressed = suppressed;
                    gs.output_notify.notify_one();
                    info!(suppressed, "Client suppress output");
                }

                rdp::headers::ShareDataPdu::RefreshRectangle(pdu) => {
                    if !pdu.areas_to_refresh.is_empty() {
                        debug!(target: "ironrdp_server::display_control", areas = pdu.areas_to_refresh.len(),
                            "Client requested Refresh Rectangle");
                        let mut gs = self.gfx_state.lock().unwrap();
                        gs.output_suppressed = false;
                        gs.refresh_requested = true;
                        gs.output_notify.notify_one();
                    }
                }

                unexpected => {
                    warn!(?unexpected, "Unexpected share data pdu");
                }
            },

            unexpected => {
                warn!(?unexpected, "Unexpected share control");
            }
        }

        Ok(false)
    }

    async fn handle_x224(
        &mut self,
        writer: &mut impl FramedWrite,
        io_channel_id: u16,
        user_channel_id: u16,
        frame: &[u8],
    ) -> Result<bool> {
        let message = decode::<X224<mcs::McsMessage<'_>>>(frame)?;
        match message.0 {
            mcs::McsMessage::SendDataRequest(data) => {
                debug!(?data, "McsMessage::SendDataRequest");
                if data.channel_id == io_channel_id {
                    return self.handle_io_channel_data(data).await;
                }

                if let Some(svc) = self.static_channels.get_by_channel_id_mut(data.channel_id) {
                    let response_pdus = svc.process(&data.user_data)?;
                    let response = server_encode_svc_messages(response_pdus, data.channel_id, user_channel_id)?;
                    writer.write_all(&response).await?;
                } else {
                    warn!(channel_id = data.channel_id, "Unexpected channel received: ID",);
                }
            }

            mcs::McsMessage::DisconnectProviderUltimatum(disconnect) => {
                if disconnect.reason == mcs::DisconnectReason::UserRequested {
                    return Ok(true);
                }
            }

            _ => {
                warn!(name = ironrdp_core::name(&message), "Unexpected mcs message");
            }
        }

        Ok(false)
    }

    async fn handle_input_event(&mut self, input: InputEventPdu) {
        for event in input.0 {
            let mut handler = self.handler.lock().await;
            match event {
                ironrdp_pdu::input::InputEvent::ScanCode(key) => {
                    handler.keyboard((key.key_code, key.flags).into());
                }

                ironrdp_pdu::input::InputEvent::Unicode(key) => {
                    handler.keyboard((key.unicode_code, key.flags).into());
                }

                ironrdp_pdu::input::InputEvent::Sync(sync) => {
                    handler.keyboard(sync.flags.into());
                }

                ironrdp_pdu::input::InputEvent::Mouse(mouse) => {
                    handler.mouse(mouse.into());
                }

                ironrdp_pdu::input::InputEvent::MouseX(mouse) => {
                    handler.mouse(mouse.into());
                }

                ironrdp_pdu::input::InputEvent::MouseRel(mouse) => {
                    handler.mouse(mouse.into());
                }

                ironrdp_pdu::input::InputEvent::Unused(_) => {}
            }
        }
    }

    async fn run_session<S>(
        &mut self,
        mut framed: TokioFramed<S>,
        mut acceptor: Acceptor,
        mut result: AcceptorResult,
        layouts: &mut watch::Receiver<Option<DisplayControlMonitorLayout>>,
    ) -> Result<TokioFramed<S>>
    where
        S: AsyncRead + AsyncWrite + Sync + Send + Unpin,
    {
        loop {
            self.handler.lock().await.reset_keyboard_state();
            let (mut reader, mut writer) = split_tokio_framed(framed);
            match self.client_accepted(&mut reader, &mut writer, result, layouts).await? {
                RunState::Continue => unreachable!(),
                RunState::DeactivationReactivation { desktop_size } => {
                    // Keep the negotiated channels and their state across a resize.
                    acceptor = Acceptor::new_deactivation_reactivation(
                        acceptor,
                        core::mem::take(&mut self.static_channels),
                        desktop_size,
                    )?;
                    framed = unsplit_tokio_framed(reader, writer);
                    (framed, result) = timeout(
                        HANDSHAKE_TIMEOUT,
                        ironrdp_acceptor::accept_finalize(framed, &mut acceptor),
                    )
                    .await
                    .context("RDP reactivation timed out")?
                    .context("RDP reactivation failed")?;
                }
                RunState::Disconnect => return Ok(unsplit_tokio_framed(reader, writer)),
            }
        }
    }

    pub fn set_credentials(&mut self, creds: Option<Credentials>) {
        *self.creds.borrow_mut() = creds;
    }
}

async fn next_desktop_resize(
    layouts: &mut watch::Receiver<Option<DisplayControlMonitorLayout>>,
    display: &Mutex<Box<dyn RdpServerDisplay>>,
) -> DesktopSize {
    const RESIZE_DEBOUNCE: Duration = Duration::from_millis(400);

    while layouts.changed().await.is_ok() {
        // A drag produces several requests. Apply the most recent one once it settles.
        while let Ok(Ok(())) = timeout(RESIZE_DEBOUNCE, layouts.changed()).await {}
        let layout = layouts.borrow_and_update().clone();
        if let Some(layout) = layout {
            let mut display = display.lock().await;
            let previous = display.size().await;
            display.request_layout(layout);
            let size = display.size().await;
            if previous != size {
                return size;
            }
        }
    }
    std::future::pending().await
}

async fn next_authenticated(
    incoming: &mut mpsc::Receiver<AcceptedConnection>,
    credentials: &RefCell<Option<Credentials>>,
) -> Option<AcceptedConnection> {
    while let Some(connection) = incoming.recv().await {
        if connection.credentials == *credentials.borrow() {
            return Some(connection);
        }
        debug!(peer = %connection.peer, "Ignoring connection authenticated with stale credentials");
    }
    None
}

async fn deactivate_all(
    io_channel_id: u16,
    user_channel_id: u16,
    writer: &mut impl FramedWrite,
) -> Result<(), anyhow::Error> {
    let pdu = ShareControlPdu::ServerDeactivateAll(ServerDeactivateAll);
    let pdu = rdp::headers::ShareControlHeader {
        share_id: 0,
        pdu_source: io_channel_id,
        share_control_pdu: pdu,
    };
    let user_data = encode_vec(&pdu)?.into();
    let pdu = SendDataIndication {
        initiator_id: user_channel_id,
        channel_id: io_channel_id,
        user_data,
    };
    let msg = encode_vec(&X224(pdu))?;
    writer.write_all(&msg).await?;
    Ok(())
}

// MS-RDPBCGR 3.3.5.10.1: report logon once, using the named form when requested.
fn logon_notification(
    creds: Option<&Credentials>,
    named_notification: bool,
    long_credentials: bool,
) -> rdp::session_info::SaveSessionInfoPdu {
    use rdp::session_info::{InfoData, InfoType, LogonInfo, LogonInfoVersion1, LogonInfoVersion2, SaveSessionInfoPdu};

    if let Some(creds) = creds.filter(|_| named_notification) {
        let domain = creds.domain.as_deref().unwrap_or_default();
        let user = creds.username.as_str();
        // ironrdp-pdu 0.7 derives UTF-16 lengths from UTF-8 byte counts. Use the plain
        // notification when the username or domain cannot be encoded losslessly by it.
        if user.is_ascii() && user.len() < 256 && !user.contains('\0')
            && domain.is_ascii() && domain.len() < 26 && !domain.contains('\0')
        {
            let logon_info = LogonInfo { session_id: 0, user_name: user.into(), domain_name: domain.into() };
            let (info_type, info_data) = if long_credentials {
                (InfoType::LogonLong, InfoData::LogonInfoV2(LogonInfoVersion2 { logon_info }))
            } else {
                (InfoType::Logon, InfoData::LogonInfoV1(LogonInfoVersion1 { logon_info }))
            };
            return SaveSessionInfoPdu { info_type, info_data };
        }
    }

    SaveSessionInfoPdu { info_type: InfoType::PlainNotify, info_data: InfoData::PlainNotify }
}

fn encode_cliprdr_pdu(pdu: ClipboardPdu<'static>) -> SvcMessage {
    SvcMessage::from(pdu).with_flags(ChannelFlags::SHOW_PROTOCOL)
}

struct SharedWriter<'w, W: FramedWrite> {
    writer: Rc<Mutex<&'w mut W>>,
}

impl<W: FramedWrite> Clone for SharedWriter<'_, W> {
    fn clone(&self) -> Self {
        Self {
            writer: Rc::clone(&self.writer),
        }
    }
}

impl<W> FramedWrite for SharedWriter<'_, W>
where
    W: FramedWrite,
{
    type WriteAllFut<'write>
        = core::pin::Pin<Box<dyn core::future::Future<Output = std::io::Result<()>> + 'write>>
    where
        Self: 'write;

    fn write_all<'a>(&'a mut self, buf: &'a [u8]) -> Self::WriteAllFut<'a> {
        Box::pin(async {
            let mut writer = self.writer.lock().await;

            writer.write_all(buf).await?;
            Ok(())
        })
    }
}

impl<'a, W: FramedWrite> SharedWriter<'a, W> {
    fn new(writer: &'a mut W) -> Self {
        Self {
            writer: Rc::new(Mutex::new(writer)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CheckedRdpHint;
    use ironrdp_pdu::PduHint as _;

    #[test]
    fn logon_notification_round_trips_in_all_supported_formats() {
        use super::{decode, encode_vec, logon_notification, Credentials};
        use ironrdp_pdu::rdp::session_info::{InfoType, SaveSessionInfoPdu};

        let creds = Credentials { username: "macrdp".into(), domain: None, password: String::new() };
        for (named, long, expected) in [
            (false, false, InfoType::PlainNotify),
            (true, false, InfoType::Logon),
            (true, true, InfoType::LogonLong),
        ] {
            let logon = logon_notification(Some(&creds), named, long);
            assert_eq!(logon.info_type, expected);
            assert_eq!(decode::<SaveSessionInfoPdu>(&encode_vec(&logon).unwrap()).unwrap(), logon);
        }
        let unsupported = Credentials { username: "远程".into(), ..creds };
        assert_eq!(logon_notification(Some(&unsupported), true, true).info_type, InfoType::PlainNotify);
    }

    #[test]
    fn checked_hints_reject_frames_that_do_not_cover_their_headers() {
        assert_eq!(CheckedRdpHint::X224.find_size(&[3, 0, 0]).unwrap(), None);
        assert!(CheckedRdpHint::X224.find_size(&[3, 0, 0, 4]).is_err());
        assert!(CheckedRdpHint::Any.find_size(&[0, 0x80, 2]).is_err());
        assert_eq!(
            CheckedRdpHint::X224.find_size(&[3, 0, 0, 7]).unwrap(),
            Some((true, 7))
        );
        assert_eq!(
            CheckedRdpHint::X224.find_size(&[0, 0x80, 3]).unwrap(),
            Some((false, 3))
        );
    }
}
