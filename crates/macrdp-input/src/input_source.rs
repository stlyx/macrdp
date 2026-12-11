use anyhow::{ensure, Result};
use core_foundation::{
    array::{CFArray, CFArrayRef},
    base::{CFType, CFTypeRef, TCFType},
    boolean::CFBoolean,
    dictionary::{CFDictionary, CFDictionaryRef},
    string::{CFString, CFStringRef},
};
use core_foundation_sys::number::kCFBooleanTrue;

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    static kTISCategoryKeyboardInputSource: CFStringRef;
    static kTISPropertyInputSourceCategory: CFStringRef;
    static kTISPropertyInputSourceID: CFStringRef;
    static kTISPropertyInputSourceIsASCIICapable: CFStringRef;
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
        TISGetInputSourceProperty(
            current.as_CFTypeRef(),
            kTISPropertyInputSourceIsASCIICapable,
        ) == kCFBooleanTrue.cast()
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

    let filter = unsafe {
        CFDictionary::from_CFType_pairs(&[
            (
                CFString::wrap_under_get_rule(kTISPropertyInputSourceCategory),
                CFString::wrap_under_get_rule(kTISCategoryKeyboardInputSource).as_CFType(),
            ),
            (
                CFString::wrap_under_get_rule(kTISPropertyInputSourceIsASCIICapable),
                CFBoolean::false_value().as_CFType(),
            ),
            (
                CFString::wrap_under_get_rule(kTISPropertyInputSourceIsSelectCapable),
                CFBoolean::true_value().as_CFType(),
            ),
        ])
    };
    let sources = unsafe { TISCreateInputSourceList(filter.as_concrete_TypeRef(), false) };
    if sources.is_null() {
        return Ok(false);
    }
    let sources = unsafe { CFArray::<CFTypeRef>::wrap_under_create_rule(sources) };
    let preferred = previous_non_ascii.as_deref().and_then(|id| {
        sources
            .iter()
            .map(|source| *source)
            .find(|&source| source_id(source).as_deref() == Some(id))
    });
    let Some(target) = preferred.or_else(|| sources.get(0).map(|source| *source)) else {
        return Ok(false);
    };
    select(target)?;
    Ok(true)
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
