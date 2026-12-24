//! The same merges and trace as the trainer this crate comes from (rust/pafast of the Pleias Baguettotron tokenizer
//! repository), on the fixtures of tests/data/golden (made by scripts/make_golden.py with that trainer).

use std::path::Path;
use std::process::Command;

#[test]
fn same_merges_as_the_original_pafast() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/golden");
    let mut cases: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).collect();
    cases.sort();
    assert!(cases.len() >= 5, "fixtures are missing in {}", root.display());
    let out = std::env::temp_dir().join(format!("pafast-golden-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    for case in cases {
        let name = case.file_name().unwrap().to_string_lossy().to_string();
        let args: Vec<String> =
            std::fs::read_to_string(case.join("args.txt")).unwrap().lines().map(String::from).collect();
        for threads in ["1", "4"] {
            for par in ["2", "20000"] {
                let (m, t) = (out.join(format!("{name}.merges")), out.join(format!("{name}.trace")));
                let st = Command::new(env!("CARGO_BIN_EXE_pafast"))
                    .current_dir(&case)
                    .arg("learn")
                    .args(&args)
                    .args(["--log-every", "0", "--threads", threads, "--parallel-threshold", par])
                    .arg("--out")
                    .arg(&m)
                    .arg("--trace")
                    .arg(&t)
                    .status()
                    .unwrap();
                assert!(st.success(), "{name}: pafast failed");
                let same =
                    |a: &Path, b: &Path| std::fs::read_to_string(a).unwrap() == std::fs::read_to_string(b).unwrap();
                assert!(
                    same(&m, &case.join("merges.txt")),
                    "{name} (threads {threads}, parallel {par}): merges differ"
                );
                assert!(same(&t, &case.join("trace.tsv")), "{name} (threads {threads}, parallel {par}): trace differs");
            }
        }
    }
}
