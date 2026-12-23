"""Build inputs for the Voice Lab adapter. Run in a copy of the v1 engine sources."""
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
SRC = Path('src')
server = (SRC / 'server.rs').read_text()
if server.count('post(chat_completions)') != 1 or server.count('.with_state(state);') != 1:
    raise RuntimeError("Expected an unmodified qwen4-h200 source tree")
tokenizer = (SRC / 'tokenizer.rs').read_text()
if 'pub fn encode(&self, text:' not in tokenizer or 'pub fn encode_data' in tokenizer:
    raise RuntimeError("Unexpected tokenizer")
v2 = 'pub fn generate_multiturn_streaming' in (SRC / 'model.rs').read_text()
# Only v1 needs the lab's CUDA workarounds. Keep the v2 kernels, native
# sparse attention, image placement and live session cache unchanged.
with Path('Cargo.toml').open('a') as cargo:
    cargo.write('\n[features]\nlab_v2 = []\n')
    if v2:
        cargo.write('default = ["lab_v2"]\n')
for patch in ([] if v2 else ['attention.patch', 'multivision.patch', 'ordering.patch']):
    subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', str(HERE / patch)], check=True)
for name in ['voice.rs', 'prompt.rs', 'tools.rs']:
    shutil.copyfile(HERE / name, SRC / name)
# Protocol literals may use special token IDs. User text, tool schemas, and
# returned data must use ordinary BPE even if they contain delimiter strings.
tokenizer += """
impl Qwen4Tokenizer {
    pub fn encode_data(&self, text: &str, out: &mut Vec<i32>) -> anyhow::Result<()> {
        for m in self.pat.find_iter(text) {
            self.bpe_encode_piece(m?.as_str().as_bytes(), out);
        }
        Ok(())
    }
}
"""
(SRC / 'tokenizer.rs').write_text(tokenizer)
server = '#[path="voice.rs"] mod voice;\n' + server.replace(
    'post(chat_completions)', 'post(voice::chat)').replace(
    '.with_state(state);', '.layer(axum::extract::DefaultBodyLimit::max(16 * 1024 * 1024)).with_state(state);')
(SRC / 'server.rs').write_text(server)
with (SRC / 'model.rs').open('a') as f:
    f.write('\nimpl Qwen4Engine { pub fn prefill_limit(&self) -> usize { self.scratch.max_t } }\n')
