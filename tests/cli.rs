#![cfg(feature = "std")]

use std::process::Command;

fn bake_and_judge(seed_args: &[&str], text: &str) -> (bool, String) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("lesson_7.txt"), text).unwrap();
    let image = dir.path().join("logic.sram");
    let bake = Command::new(env!("CARGO_BIN_EXE_bake"))
        .arg("-d")
        .arg(dir.path())
        .arg("-o")
        .arg(&image)
        .args(if seed_args.is_empty() {
            vec![]
        } else {
            vec!["-s", seed_args[0]]
        })
        .output()
        .unwrap();
    assert!(
        bake.status.success(),
        "{}",
        String::from_utf8_lossy(&bake.stderr)
    );
    let mut judge = Command::new(env!("CARGO_BIN_EXE_judge"));
    judge.arg("--sram").arg(&image).arg("-v").arg(text);
    if !seed_args.is_empty() {
        judge.args(["-S", seed_args[0]]);
    }
    let out = judge.output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn default_and_hex_seeds_work() {
    for seed in [&[][..], &["0xBEEF"], &["48879"]] {
        let (ok, out) = bake_and_judge(seed, "an answer");
        assert!(ok && out.contains("MATCH 7"), "{seed:?}: {out}");
    }
}

#[test]
fn verbose_judge_of_long_non_ascii_input() {
    // Byte 50 falls inside a character.
    let text = format!("a{}", "é".repeat(60));
    let (ok, out) = bake_and_judge(&[], &text);
    assert!(ok, "{out}");
}
