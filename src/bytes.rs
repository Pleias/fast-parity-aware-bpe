//! The byte-level alphabet (GPT-2 / Hugging Face `ByteLevel`) and the whole-characters rule.

/// Byte of each byte-level symbol (indexed by code point), -1 for other characters. This is the inverse of the
/// GPT-2 byte-to-character table that Hugging Face `ByteLevel` uses.
pub(crate) fn byte_decoder() -> Vec<i16> {
    let mut bs: Vec<u32> = (0x21..=0x7E).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut dec = vec![-1i16; 512];
    for (b, c) in bs.iter().zip(cs.iter()) {
        dec[*c as usize] = *b as i16;
    }
    dec
}

/// The 256 byte-level symbols, sorted by code point (the base vocabulary of a byte-level BPE tokenizer).
pub fn byte_alphabet() -> Vec<char> {
    let dec = byte_decoder();
    (0..dec.len() as u32).filter(|&c| dec[c as usize] >= 0).filter_map(char::from_u32).collect()
}

/// The whole-characters rule: the bytes of a merged token are valid UTF-8 (whole characters), or a proper prefix of
/// one character (a lead byte and some of its continuation bytes, nothing before it). So a partial character can
/// only grow into its own character. A string with a character outside the byte-level alphabet is not checked.
pub(crate) fn whole_chars_ok(s: &str, dec: &[i16]) -> bool {
    let mut bytes = Vec::with_capacity(s.len());
    for c in s.chars() {
        let i = c as usize;
        if i >= dec.len() || dec[i] < 0 {
            return true;
        }
        bytes.push(dec[i] as u8);
    }
    if std::str::from_utf8(&bytes).is_ok() {
        return true;
    }
    let b0 = bytes[0];
    let need = if b0 & 0xE0 == 0xC0 {
        2
    } else if b0 & 0xF0 == 0xE0 {
        3
    } else if b0 & 0xF8 == 0xF0 {
        4
    } else {
        return false;
    };
    bytes.len() < need && bytes[1..].iter().all(|&b| b & 0xC0 == 0x80)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(bytes: &[u8]) -> String {
        let dec = byte_decoder();
        bytes
            .iter()
            .map(|&b| char::from_u32(dec.iter().position(|&x| x == b as i16).unwrap() as u32).unwrap())
            .collect()
    }

    #[test]
    fn alphabet_has_256_symbols() {
        let a = byte_alphabet();
        assert_eq!(a.len(), 256);
        assert!(a.contains(&'Ġ') && a.contains(&'Ċ') && a.contains(&'a'));
    }

    #[test]
    fn whole_chars_rule() {
        let dec = byte_decoder();
        let e = "é".as_bytes(); // C3 A9
        let ch = "中".as_bytes(); // E4 B8 AD
        assert!(whole_chars_ok(&enc(b"ab"), &dec));
        assert!(whole_chars_ok(&enc(e), &dec));
        assert!(whole_chars_ok(&enc(&ch[..2]), &dec), "a proper prefix of one character");
        assert!(!whole_chars_ok(&enc(&ch[1..]), &dec), "continuation bytes only");
        assert!(!whole_chars_ok(&enc(&[b'a', ch[0]]), &dec), "a letter and a lead byte");
        assert!(!whole_chars_ok(&enc(&[e[0], e[1], ch[0]]), &dec), "a character and a lead byte");
        assert!(whole_chars_ok("a中", &dec), "a character outside the byte-level alphabet: not checked");
    }
}
