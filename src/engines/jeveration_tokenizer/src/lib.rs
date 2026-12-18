// Native tokenizer bridge; no network, Python or Node at runtime.
use std::{panic::{catch_unwind, AssertUnwindSafe}, slice, str};
use tokenizers::Tokenizer;

fn load_tokenizer(bytes: &[u8]) -> Result<Tokenizer, String> {
    Tokenizer::from_bytes(bytes).map_err(|e| e.to_string())
}
fn encode(bytes: &[u8], prompt: &str, special: bool) -> Result<Vec<u32>, String> {
    let tokenizer = load_tokenizer(bytes)?;
    let output = tokenizer.encode(prompt, special).map_err(|e| e.to_string())?;
    Ok(output.get_ids().to_vec())
}
// JS String.trim and /\s+/ match these ECMAScript whitespace codepoints.
fn js_space(c: char) -> bool {
    matches!(c, '\u{0009}'..='\u{000d}' | '\u{0020}' | '\u{00a0}' | '\u{1680}' |
        '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}' | '\u{feff}')
}
fn clip_text(prompt: &str) -> String {
    prompt.to_lowercase().trim_matches(js_space).split(js_space)
        .filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
}
// Caller owns all buffers. On error returns -1, leaves output unused.
// SAFETY: pointers refer to valid nonoverlapping buffers of the given lengths.
#[no_mangle]
pub unsafe extern "C" fn sight_jev_encode(
    model: *const u8, model_len: usize, prompt: *const u8, prompt_len: usize,
    clip: bool, output: *mut i64, capacity: usize,
) -> i32 {
    if model.is_null() || prompt.is_null() || output.is_null() ||
       model_len == 0 || model_len > 32*1024*1024 || prompt_len > 32768 ||
       capacity != if clip { 77 } else { 128 } {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let bytes = slice::from_raw_parts(model, model_len);
        let text = str::from_utf8(slice::from_raw_parts(prompt, prompt_len)).map_err(|e| e.to_string())?;
        let cleaned = if clip { clip_text(text) } else { text.to_owned() };
        let ids = encode(bytes, &cleaned, clip)?;
        let dest = slice::from_raw_parts_mut(output, capacity);
        dest.fill(0);
        let n = ids.len().min(capacity);
        for i in 0..n { dest[i] = ids[i] as i64; }
        if clip && n == capacity { dest[n-1] = *ids.last().ok_or("empty CLIP encoding")? as i64; }
        Ok::<i32,String>(n as i32)
    })).ok().and_then(Result::ok).unwrap_or(-1)
}
#[cfg(test)]
mod tests {
    #[test]
    fn missing_model_rejected() {
        assert!(super::load_tokenizer(b"not a tokenizer").is_err());
    }
    #[test]
    fn clip_whitespace_matches_js() {
        assert_eq!(super::clip_text("\u{feff}  Hello\n\u{a0}WORLD \t"),"hello world");
        assert_eq!(super::clip_text("a\u{85}b"),"a\u{85}b");
    }
}
