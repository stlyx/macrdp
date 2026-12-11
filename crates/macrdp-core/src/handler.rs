use ironrdp_server::{KeyboardEvent, MouseEvent, RdpServerInputHandler};
use macrdp_capture::Rect;
use macrdp_input::{KeyboardInjector, MouseButton, MouseInjector};
use std::sync::{Arc, Mutex};

/// Maps RDP desktop coordinates to macOS logical coordinates.
///
/// Scale relative to the captured content so letterbox padding does not shift clicks.
#[derive(Debug, Clone)]
pub struct MouseCoordMapper(Arc<Mutex<CoordState>>);

#[derive(Debug)]
struct CoordState {
    logical_w: f64,
    logical_h: f64,
    rdp_w: u16,
    rdp_h: u16,
    content_rect: Option<Rect>,
}

impl MouseCoordMapper {
    pub fn new(logical_w: u16, logical_h: u16, rdp_w: u16, rdp_h: u16) -> Self {
        tracing::info!(
            logical_w, logical_h, rdp_w, rdp_h,
            "MouseCoordMapper initialized"
        );
        Self(Arc::new(Mutex::new(CoordState {
            logical_w: logical_w as f64,
            logical_h: logical_h as f64,
            rdp_w: rdp_w.max(1),
            rdp_h: rdp_h.max(1),
            content_rect: None,
        })))
    }

    pub fn map(&self, rdp_x: u16, rdp_y: u16) -> (u16, u16) {
        let s = self.0.lock().unwrap();
        let (left, top, width, height) = match &s.content_rect {
            Some(rect) => (rect.x, rect.y, rect.width, rect.height),
            None => (0, 0, u32::from(s.rdp_w), u32::from(s.rdp_h)),
        };
        let map_axis = |point: u16, origin: u32, extent: u32, logical: f64| {
            // Use the pixel center when a remote pixel covers more than one logical point.
            let offset = f64::from(point) - f64::from(origin) + 0.5;
            (offset * logical / f64::from(extent)).clamp(0.0, (logical - 1.0).max(0.0)) as u16
        };
        (
            map_axis(rdp_x, left, width, s.logical_w),
            map_axis(rdp_y, top, height, s.logical_h),
        )
    }

    pub fn update_capture_rect(&self, width: u32, height: u32, rect: Rect) {
        let mut s = self.0.lock().unwrap();
        if (width, height) == (u32::from(s.rdp_w), u32::from(s.rdp_h))
            && s.content_rect.as_ref() != Some(&rect)
        {
            tracing::info!(
                x = rect.x, y = rect.y, width = rect.width, height = rect.height,
                "Mouse coordinates aligned to captured content"
            );
            s.content_rect = Some(rect);
        }
    }

    /// Clamp an RDP desktop position (e.g. last position + relative delta) into the desktop.
    pub fn clamp_rdp(&self, x: i32, y: i32) -> (u16, u16) {
        let s = self.0.lock().unwrap();
        let clamp = |v: i32, max: u16| v.clamp(0, i32::from(max) - 1) as u16;
        (clamp(x, s.rdp_w), clamp(y, s.rdp_h))
    }

    /// RDP pixels per macOS logical point (horizontal).
    pub fn scale(&self) -> f64 {
        let s = self.0.lock().unwrap();
        f64::from(s.rdp_w) / s.logical_w.max(1.0)
    }

    pub fn update_rdp_size(&self, rdp_w: u16, rdp_h: u16) {
        let mut s = self.0.lock().unwrap();
        let old_w = s.rdp_w;
        let old_h = s.rdp_h;
        s.rdp_w = rdp_w.max(1);
        s.rdp_h = rdp_h.max(1);
        s.content_rect = None;
        tracing::info!(
            new_rdp_w = rdp_w, new_rdp_h = rdp_h,
            old_rdp_w = old_w, old_rdp_h = old_h,
            logical_w = s.logical_w, logical_h = s.logical_h,
            "MouseCoordMapper: RDP desktop size updated"
        );
    }
}

/// Bridges RDP input events to macOS CGEvent injection
pub struct MacInputHandler {
    keyboard: Option<KeyboardInjector>,
    mouse: Option<MouseInjector>,
    last_mouse_x: u16,
    last_mouse_y: u16,
    /// Last pointer position in RDP desktop pixels (base for relative moves).
    last_rdp: (u16, u16),
    coord_mapper: MouseCoordMapper,
}

impl MacInputHandler {
    pub fn new(coord_mapper: MouseCoordMapper) -> Self {
        let keyboard = KeyboardInjector::new()
            .map_err(|e| tracing::error!("Failed to create keyboard injector: {e}"))
            .ok();
        let mouse = MouseInjector::new()
            .map_err(|e| tracing::error!("Failed to create mouse injector: {e}"))
            .ok();

        if keyboard.is_none() || mouse.is_none() {
            tracing::warn!(
                "Input injection may fail — ensure Accessibility permission is granted"
            );
        }

        Self {
            keyboard,
            mouse,
            last_mouse_x: 0,
            last_mouse_y: 0,
            last_rdp: (0, 0),
            coord_mapper,
        }
    }
}

impl RdpServerInputHandler for MacInputHandler {
    fn reset_keyboard_state(&mut self) {
        if let Some(keyboard) = &self.keyboard {
            keyboard.reset_keyboard_state();
        }
    }

    fn keyboard(&mut self, event: KeyboardEvent) {
        let Some(kb) = &self.keyboard else { return };

        let result = match event {
            KeyboardEvent::Pressed { code, extended } => kb.inject_key(code, extended, true),
            KeyboardEvent::Released { code, extended } => kb.inject_key(code, extended, false),
            KeyboardEvent::UnicodePressed(ch) => kb.inject_unicode(ch, true),
            KeyboardEvent::UnicodeReleased(ch) => kb.inject_unicode(ch, false),
            KeyboardEvent::Synchronize(_flags) => {
                tracing::debug!("Keyboard synchronize event (ignored)");
                Ok(())
            }
        };

        if let Err(e) = result {
            tracing::warn!("Keyboard injection failed: {e}");
        }
    }

    fn mouse(&mut self, event: MouseEvent) {
        let Some(m) = &mut self.mouse else { return };

        let result = match event {
            MouseEvent::Move { x, y } => {
                self.last_rdp = (x, y);
                let (mx, my) = self.coord_mapper.map(x, y);
                self.last_mouse_x = mx;
                self.last_mouse_y = my;
                m.move_to(mx, my)
            }
            // TS_POINTERREL_EVENT (we advertise INPUT_FLAG_MOUSE_RELATIVE): deltas in RDP pixels,
            // accumulated in RDP space so sub-point moves on HiDPI are not rounded away.
            MouseEvent::RelMove { x, y } => {
                let (rx, ry) = self.coord_mapper.clamp_rdp(
                    i32::from(self.last_rdp.0).saturating_add(x),
                    i32::from(self.last_rdp.1).saturating_add(y),
                );
                self.last_rdp = (rx, ry);
                let (mx, my) = self.coord_mapper.map(rx, ry);
                self.last_mouse_x = mx;
                self.last_mouse_y = my;
                m.move_to(mx, my)
            }
            MouseEvent::LeftPressed => {
                m.button_event(MouseButton::Left, true, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::LeftReleased => {
                m.button_event(MouseButton::Left, false, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::RightPressed => {
                m.button_event(MouseButton::Right, true, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::RightReleased => {
                m.button_event(MouseButton::Right, false, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::MiddlePressed => {
                m.button_event(MouseButton::Middle, true, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::MiddleReleased => {
                m.button_event(MouseButton::Middle, false, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::Button4Pressed => {
                m.button_event(MouseButton::Back, true, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::Button4Released => {
                m.button_event(MouseButton::Back, false, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::Button5Pressed => {
                m.button_event(MouseButton::Forward, true, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::Button5Released => {
                m.button_event(MouseButton::Forward, false, self.last_mouse_x, self.last_mouse_y)
            }
            MouseEvent::VerticalScroll { value } => m.scroll(value, 0),
            MouseEvent::Scroll { x, y } => m.scroll(
                y.clamp(i16::MIN.into(), i16::MAX.into()) as i16,
                x.clamp(i16::MIN.into(), i16::MAX.into()) as i16,
            ),
        };

        if let Err(e) = result {
            tracing::warn!("Mouse injection failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MouseCoordMapper, Rect};

    #[test]
    fn clicks_follow_content_across_letterbox_resize_and_fallback() {
        let m = MouseCoordMapper::new(1680, 1050, 2560, 1440);
        m.update_capture_rect(2560, 1440, Rect { x: 128, y: 0, width: 2304, height: 1440 });
        assert_eq!(m.map(128, 0), (0, 0));
        assert_eq!(m.map(1280, 720), (840, 525));
        assert_eq!(m.map(2431, 1439), (1679, 1049));
        assert_eq!(m.map(2559, 1439), (1679, 1049));

        m.update_rdp_size(1280, 960);
        m.update_capture_rect(1280, 960, Rect { x: 0, y: 80, width: 1280, height: 800 });
        assert_eq!(m.map(0, 80), (0, 0));
        assert_eq!(m.map(640, 480), (840, 525));
        assert_eq!(m.map(1279, 959), (1679, 1049));

        m.update_capture_rect(1280, 960, Rect { x: 0, y: 0, width: 1280, height: 960 });
        assert_eq!(m.map(0, 80), (0, 88));
    }

    #[test]
    fn relative_moves_clamp_to_desktop() {
        let m = MouseCoordMapper::new(1920, 1080, 3840, 2160);
        assert_eq!(m.clamp_rdp(-5, 100), (0, 100));
        assert_eq!(m.clamp_rdp(5000, 3000), (3839, 2159));
        // One RDP pixel on a 2x desktop is half a point: tracked in RDP space, two steps = 1 pt.
        assert_eq!(m.map(1001, 0).0, 500);
        assert_eq!(m.map(1002, 0).0, 501);
    }
}
