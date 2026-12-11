use anyhow::{ensure, Result};
use core_foundation::{
    array::{CFArray, CFArrayRef},
    base::{CFEqual, CFType, CFTypeRef, TCFType},
    dictionary::CFDictionaryRef,
    string::{CFString, CFStringRef},
};
use core_foundation_sys::number::kCFBooleanTrue;

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    static kTISCategoryKeyboardInputSource: CFStringRef;
    static kTISPropertyInputSourceCategory: CFStringRef;
    static kTISPropertyInputSourceID: CFStringRef;
    static kTISPropertyInputSourceIsASCIICapable: CFStringRef;
    static kTISPropertyInputSourceIsEnabled: CFStringRef;
    static kTISPropertyInputSourceIsSelectCapable: CFStringRef;

    fn TISCopyCurrentKeyboardInputSource() -> CFTypeRef;
    fn TISCopyCurrentASCIICapableKeyboardInputSource() -> CFTypeRef;
    fn TISCreateInputSourceList(properties: CFDictionaryRef, include_all: bool) -> CFArrayRef;
    fn TISGetInputSourceProperty(source: CFTypeRef, property: CFStringRef) -> CFTypeRef;
    fn TISSelectInputSource(source: CFTypeRef) -> i32;
}

/// Switch between macOS's ASCII source and the most recently used non-ASCII source.
/// Returns false when there is no alternate source.
pub(super) fn switch(previous_non_ascii: &mut Option<String>) -> Result<bool> {
    let current = unsafe { TISCopyCurrentKeyboardInputSource() };
    if current.is_null() {
        return Ok(false);
    }
    let current = unsafe { CFType::wrap_under_create_rule(current) };
    let ascii = unsafe {
        source_flag(
            current.as_CFTypeRef(),
            kTISPropertyInputSourceIsASCIICapable,
        )
    };

    if !ascii {
        let target = unsafe { TISCopyCurrentASCIICapableKeyboardInputSource() };
        if target.is_null() {
            return Ok(false);
        }
        let target = unsafe { CFType::wrap_under_create_rule(target) };
        select(target.as_CFTypeRef())?;
        *previous_non_ascii = source_id(current.as_CFTypeRef());
        return Ok(true);
    }

    // Filter the active list ourselves. A TIS property dictionary can match
    // cached modes that are absent from the user's enabled input sources.
    let sources = unsafe { TISCreateInputSourceList(std::ptr::null(), false) };
    if sources.is_null() {
        return Ok(false);
    }
    let sources = unsafe { CFArray::<CFTypeRef>::wrap_under_create_rule(sources) };
    let mut candidates = sources
        .iter()
        .map(|source| *source)
        .filter(|&source| is_non_ascii_keyboard_source(source));
    let Some(first) = candidates.next() else {
        return Ok(false);
    };
    let target = match previous_non_ascii.as_deref() {
        Some(id) if source_id(first).as_deref() != Some(id) => candidates
            .find(|&source| source_id(source).as_deref() == Some(id))
            .unwrap_or(first),
        _ => first,
    };
    select(target)?;
    Ok(true)
}

fn source_flag(source: CFTypeRef, property: CFStringRef) -> bool {
    unsafe { TISGetInputSourceProperty(source, property) == kCFBooleanTrue.cast() }
}

fn is_non_ascii_keyboard_source(source: CFTypeRef) -> bool {
    unsafe {
        let category = TISGetInputSourceProperty(source, kTISPropertyInputSourceCategory);
        !category.is_null()
            && CFEqual(category, kTISCategoryKeyboardInputSource.cast()) != 0
            && source_flag(source, kTISPropertyInputSourceIsEnabled)
            && source_flag(source, kTISPropertyInputSourceIsSelectCapable)
            && !source_flag(source, kTISPropertyInputSourceIsASCIICapable)
    }
}

fn source_id(source: CFTypeRef) -> Option<String> {
    let id = unsafe { TISGetInputSourceProperty(source, kTISPropertyInputSourceID) };
    (!id.is_null()).then(|| unsafe { CFString::wrap_under_get_rule(id.cast()).to_string() })
}

fn select(source: CFTypeRef) -> Result<()> {
    let status = unsafe { TISSelectInputSource(source) };
    ensure!(
        status == 0,
        "macOS input source selection failed ({status})"
    );
    Ok(())
}
