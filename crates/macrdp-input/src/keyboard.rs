use anyhow::Result;
use core_graphics::event::{
    CGEvent, CGEventFlags, CGEventTapLocation, CGEventType, CGKeyCode, KeyCode,
};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::input_source;
use crate::keymap::scancode_to_keycode;

const CAPS_LOCK_KEYCODE: CGKeyCode = 0x39;
const CAPS_LOCK_HOLD: Duration = Duration::from_millis(500);

extern "C" {
    fn CGEventSourceFlagsState(state: CGEventSourceStateID) -> u64;
}

#[derive(Debug, PartialEq, Eq)]
enum CapsLockAction {
    SwitchInputSource,
    ToggleLock,
}

#[derive(Default)]
struct CapsLock {
    pressed_at: Option<Instant>,
    previous_non_ascii: Option<String>,
}

impl CapsLock {
    fn key_event(&mut self, pressed: bool, now: Instant) -> Option<CapsLockAction> {
        if pressed {
            self.pressed_at.get_or_insert(now);
            return None;
        }
        let held = now.duration_since(self.pressed_at.take()?);
        Some(if held < CAPS_LOCK_HOLD {
            CapsLockAction::SwitchInputSource
        } else {
            CapsLockAction::ToggleLock
        })
    }
}

fn flags_for_key(mut flags: CGEventFlags, keycode: CGKeyCode) -> CGEventFlags {
    // RDP has no mapped Fn key. Inherited Fn can turn letters into shortcuts.
    flags.remove(CGEventFlags::CGEventFlagSecondaryFn);

    // CGEvent inherits the HID flags from the previous key. macOS marks
    // arrow keys as NumericPad too, so a following punctuation key can
    // otherwise look like keypad input to an input method.
    flags.set(
        CGEventFlags::CGEventFlagNumericPad,
        matches!(
            keycode,
            KeyCode::ANSI_KEYPAD_DECIMAL
                | KeyCode::ANSI_KEYPAD_MULTIPLY
                | KeyCode::ANSI_KEYPAD_PLUS
                | KeyCode::ANSI_KEYPAD_DIVIDE
                | KeyCode::ANSI_KEYPAD_ENTER
                | KeyCode::ANSI_KEYPAD_MINUS
                | KeyCode::ANSI_KEYPAD_EQUAL..=KeyCode::ANSI_KEYPAD_7
                | KeyCode::ANSI_KEYPAD_8
                | KeyCode::ANSI_KEYPAD_9
                | KeyCode::JIS_KEYPAD_COMMA
                | KeyCode::LEFT_ARROW..=KeyCode::UP_ARROW
        ),
    );
    flags
}

pub struct KeyboardInjector {
    caps_lock: Mutex<CapsLock>,
}

impl KeyboardInjector {
    pub fn new() -> Result<Self> {
        // Verify we can create an event source (permission check)
        let _ = CGEventSource::new(CGEventSourceStateID::HIDSystemState).map_err(|_| {
            anyhow::anyhow!("Failed to create CGEventSource — check Accessibility permission")
        })?;
        Ok(Self {
            caps_lock: Mutex::default(),
        })
    }

    fn source() -> Result<CGEventSource> {
        CGEventSource::new(CGEventSourceStateID::HIDSystemState)
            .map_err(|_| anyhow::anyhow!("Failed to create CGEventSource"))
    }

    fn post(event: &CGEvent, keycode: CGKeyCode) {
        event.set_flags(flags_for_key(event.get_flags(), keycode));
        event.post(CGEventTapLocation::HID);
    }

    pub fn reset_keyboard_state(&self) {
        self.caps_lock.lock().unwrap().pressed_at = None;
    }

    fn caps_lock_key(&self, pressed: bool) -> Result<()> {
        let mut caps_lock = self.caps_lock.lock().unwrap();
        match caps_lock.key_event(pressed, Instant::now()) {
            Some(CapsLockAction::SwitchInputSource) => {
                if !input_source::switch(&mut caps_lock.previous_non_ascii)? {
                    Self::toggle_caps_lock()?;
                }
            }
            Some(CapsLockAction::ToggleLock) => Self::toggle_caps_lock()?,
            None => {}
        }
        Ok(())
    }

    fn toggle_caps_lock() -> Result<()> {
        let caps = CGEventFlags::CGEventFlagAlphaShift;
        let system_flags = unsafe { CGEventSourceFlagsState(CGEventSourceStateID::HIDSystemState) };
        let enable = system_flags & caps.bits() == 0;
        let event = CGEvent::new_keyboard_event(Self::source()?, CAPS_LOCK_KEYCODE, enable)
            .map_err(|_| anyhow::anyhow!("Failed to create Caps Lock event"))?;
        let mut flags = event.get_flags();
        flags.set(caps, enable);
        event.set_flags(flags);
        event.set_type(CGEventType::FlagsChanged);
        Self::post(&event, CAPS_LOCK_KEYCODE);
        Ok(())
    }

    /// Inject a key press or release event
    pub fn inject_key(&self, scancode: u8, extended: bool, pressed: bool) -> Result<()> {
        let keycode = match scancode_to_keycode(scancode, extended) {
            Some(kc) => kc,
            None => {
                tracing::warn!(scancode, extended, "Unknown scancode, ignoring");
                return Ok(());
            }
        };
        if keycode == CAPS_LOCK_KEYCODE {
            return self.caps_lock_key(pressed);
        }

        let source = Self::source()?;
        let event = CGEvent::new_keyboard_event(source, keycode as CGKeyCode, pressed)
            .map_err(|_| anyhow::anyhow!("Failed to create keyboard event"))?;

        Self::post(&event, keycode);
        tracing::trace!(scancode, keycode, pressed, "Keyboard event injected");
        Ok(())
    }

    /// Inject a unicode character press/release
    pub fn inject_unicode(&self, ch: u16, pressed: bool) -> Result<()> {
        let source = Self::source()?;
        let event = CGEvent::new_keyboard_event(source, 0, pressed)
            .map_err(|_| anyhow::anyhow!("Failed to create unicode event"))?;

        if pressed {
            event.set_string_from_utf16_unchecked(&[ch]);
        }

        Self::post(&event, 0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keypad_flag_depends_on_the_current_key() {
        let keypad = CGEventFlags::CGEventFlagNumericPad;
        let shift = CGEventFlags::CGEventFlagShift;
        let inherited = keypad | shift | CGEventFlags::CGEventFlagSecondaryFn;

        for key in [KeyCode::ANSI_COMMA, KeyCode::ANSI_PERIOD, KeyCode::ANSI_A] {
            assert_eq!(flags_for_key(inherited, key), shift);
        }
        for key in [KeyCode::ANSI_KEYPAD_DECIMAL, KeyCode::LEFT_ARROW] {
            assert_eq!(flags_for_key(shift, key), shift | keypad);
        }
    }

    #[test]
    fn short_caps_lock_press_switches_input_source_once() {
        let mut caps_lock = CapsLock::default();
        let start = Instant::now();

        assert_eq!(caps_lock.key_event(true, start), None);
        let release = start + Duration::from_millis(86);
        assert_eq!(
            caps_lock.key_event(false, release),
            Some(CapsLockAction::SwitchInputSource)
        );
        assert_eq!(caps_lock.key_event(false, release), None);
    }

    #[test]
    fn repeated_down_events_do_not_restart_caps_lock_hold() {
        let mut caps_lock = CapsLock::default();
        let start = Instant::now();

        assert_eq!(caps_lock.key_event(false, start), None);
        assert_eq!(caps_lock.key_event(true, start), None);
        let repeat = start + CAPS_LOCK_HOLD - Duration::from_millis(1);
        assert_eq!(caps_lock.key_event(true, repeat), None);
        assert_eq!(
            caps_lock.key_event(false, start + CAPS_LOCK_HOLD),
            Some(CapsLockAction::ToggleLock)
        );
    }
}
