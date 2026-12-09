use ironrdp_core::{invalid_field_err, DecodeResult};
use ironrdp_pdu::{self, Action, PduHint};

#[derive(Debug)]
pub enum CheckedRdpHint {
    Any,
    X224,
}

impl PduHint for CheckedRdpHint {
    fn find_size(&self, bytes: &[u8]) -> DecodeResult<Option<(bool, usize)>> {
        let Some(info) = ironrdp_pdu::find_size(bytes)? else {
            return Ok(None);
        };

        let minimum = match info.action {
            Action::X224 => 7, // Four-byte TPKT header and three-byte X.224 TPDU.
            Action::FastPath => 2 + usize::from(bytes[1] & 0x80 != 0),
        };
        if info.length < minimum {
            return Err(invalid_field_err!(
                "RDP frame",
                "length",
                "shorter than its header"
            ));
        }

        Ok(Some((
            matches!(self, Self::Any) || info.action == Action::X224,
            info.length,
        )))
    }
}
