use std::cell::RefCell;
use std::net::SocketAddr;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context as _, Result};
use futures_util::stream::{FuturesUnordered, StreamExt as _};
use ironrdp_acceptor::{Acceptor, AcceptorResult, BeginResult, DesktopSize};
use ironrdp_cliprdr::CliprdrServer;
use ironrdp_pdu::gcc::ChannelName;
use ironrdp_rdpsnd::server::RdpsndServer;
use ironrdp_tokio::TokioFramed;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, Mutex};
use tokio::time::{sleep, timeout};
use tokio_rustls::server::TlsStream;
use tracing::{debug, warn};

use crate::display::RdpServerDisplay;
use crate::gfx::GfxState;
use crate::{capabilities, Credentials, RdpServerOptions, RdpServerSecurity};

pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_HANDSHAKES: usize = 8;

pub(crate) enum Transport {
    Plain(TokioFramed<TcpStream>),
    Tls(TokioFramed<Box<TlsStream<TcpStream>>>),
}

pub(crate) struct AcceptedConnection {
    pub transport: Transport,
    pub acceptor: Acceptor,
    pub result: AcceptorResult,
    pub peer: SocketAddr,
    pub resolution: Option<String>,
    pub credentials: Option<Credentials>,
}

pub(crate) struct ConnectionSetup {
    pub opts: RdpServerOptions,
    pub display: Arc<Mutex<Box<dyn RdpServerDisplay>>>,
    pub gfx_state: Arc<std::sync::Mutex<GfxState>>,
    pub credentials: Rc<RefCell<Option<Credentials>>>,
    pub clipboard: bool,
    pub sound: bool,
}

pub(crate) fn parse_resolution(resolution: &str) -> Option<DesktopSize> {
    let (width, height) = resolution.split_once('x')?;
    Some(DesktopSize {
        width: width.parse().ok()?,
        height: height.parse().ok()?,
    })
}

impl ConnectionSetup {
    pub async fn accept_connections(
        &self,
        listener: TcpListener,
        accepted: mpsc::Sender<AcceptedConnection>,
    ) -> Result<()> {
        let mut handshakes = FuturesUnordered::new();
        loop {
            tokio::select! {
                socket = listener.accept(), if handshakes.len() < MAX_HANDSHAKES => {
                    match socket {
                        Ok((stream, peer)) => {
                            handshakes.push(async move { (peer, self.handshake(stream, peer).await) });
                        }
                        Err(error) => {
                            warn!(%error, "RDP TCP accept failed");
                            sleep(Duration::from_millis(100)).await;
                        }
                    }
                }
                Some((peer, result)) = handshakes.next() => {
                    match result {
                        Ok(connection) => {
                            if accepted.send(connection).await.is_err() {
                                return Ok(());
                            }
                        }
                        Err(error) => debug!(%peer, error = %format_args!("{error:#}"), "RDP handshake ended"),
                    }
                }
            }
        }
    }

    pub async fn handshake(
        &self,
        stream: TcpStream,
        peer: SocketAddr,
    ) -> Result<AcceptedConnection> {
        timeout(HANDSHAKE_TIMEOUT, self.prepare(stream, peer))
            .await
            .context("RDP handshake timed out")?
    }

    async fn prepare(&self, stream: TcpStream, peer: SocketAddr) -> Result<AcceptedConnection> {
        // SVC chunks are small, so Nagle would add latency to frame delivery.
        if let Err(error) = stream.set_nodelay(true) {
            warn!(%peer, %error, "Failed to set TCP_NODELAY");
        }

        let credentials = self.credentials.borrow().clone();
        let resolution = self.gfx_state.lock().unwrap().resolution.clone();
        let size = match resolution.as_deref().and_then(parse_resolution) {
            Some(size) => size,
            None => self.display.lock().await.initial_size().await,
        };
        let mut acceptor = Acceptor::new(
            self.opts.security.flag(),
            size,
            capabilities::capabilities(&self.opts, size),
            credentials.clone(),
        );

        // Reserve channel IDs without creating audio, clipboard, or display backends.
        if self.clipboard {
            acceptor.defer_static_channel::<CliprdrServer>(ChannelName::from_static(b"cliprdr\0"));
        }
        if self.sound {
            acceptor.defer_static_channel::<RdpsndServer>(RdpsndServer::NAME);
        }
        acceptor
            .defer_static_channel::<ironrdp_dvc::DrdynvcServer>(ironrdp_dvc::DrdynvcServer::NAME);

        let begin = ironrdp_acceptor::accept_begin(TokioFramed::new(stream), &mut acceptor)
            .await
            .context("RDP negotiation failed")?;
        let (transport, result) = match begin {
            BeginResult::Continue(framed) => {
                let (framed, result) = ironrdp_acceptor::accept_finalize(framed, &mut acceptor)
                    .await
                    .context("RDP activation failed")?;
                (Transport::Plain(framed), result)
            }
            BeginResult::ShouldUpgrade(stream) => {
                let tls = match &self.opts.security {
                    RdpServerSecurity::Tls(tls) | RdpServerSecurity::Hybrid((tls, _)) => tls,
                    RdpServerSecurity::None => bail!("unexpected TLS upgrade"),
                };
                let stream = tls
                    .accept(stream)
                    .await
                    .context("RDP TLS handshake failed")?;
                let mut framed = TokioFramed::new(Box::new(stream));
                acceptor.mark_security_upgrade_as_done();
                if let RdpServerSecurity::Hybrid((_, public_key)) = &self.opts.security {
                    ironrdp_acceptor::accept_credssp(
                        &mut framed,
                        &mut acceptor,
                        &mut ironrdp_tokio::reqwest::ReqwestNetworkClient::new(),
                        peer.to_string().into(),
                        public_key.clone(),
                        None,
                    )
                    .await
                    .context("RDP NLA authentication failed")?;
                }
                // TLS-only clients are authenticated here by the Client Info credential check.
                let (framed, result) = ironrdp_acceptor::accept_finalize(framed, &mut acceptor)
                    .await
                    .context("RDP activation failed")?;
                (Transport::Tls(framed), result)
            }
        };

        Ok(AcceptedConnection {
            transport,
            acceptor,
            result,
            peer,
            resolution,
            credentials,
        })
    }
}
