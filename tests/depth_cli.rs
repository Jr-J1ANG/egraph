use std::{fs, process::Command};

#[test]
fn auto_score_and_pool_limit_are_visible_in_every_mode() {
    let path = std::env::temp_dir().join(format!("depth-cli-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_egraph"))
            .current_dir(&path)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    for (md, n) in [
        (0, 8192),
        (2, 8192),
        (3, 16384),
        (6, 16384),
        (7, 32768),
        (10, 32768),
    ] {
        let mut src = "n0 = x\n".to_string();
        for i in 1..=md {
            src += &format!("n{i} = n{} * n0\n", i - 1);
        }
        fs::write(path.join("input"), format!("{src}outputs = n{md}\n")).unwrap();
        let auto = run(&["--score", "input"]);
        assert_eq!(auto, run(&["--score", "input", &n.to_string()]));
        if md == 0 {
            assert!(
                run(&["--optimize", "input", "identity"])
                    .contains("extract_ms=5 visits=0 truncated=0 truncation_rate=0.00000000")
            );
        }
        if md == 7 {
            let out = run(&["--optimize", "input", "best", "--extract-ms", "0"]);
            let budget = out
                .lines()
                .find(|line| line.starts_with("budget=7 "))
                .unwrap();
            assert!(budget.contains("budget_N=32768"), "{out}");
            assert!(
                out.contains("extract_ms=0 visits=")
                    && out.ends_with("truncation_rate=1.00000000\n"),
                "{out}"
            );
            let actual = run(&["--score", "best"]);
            let cost = actual
                .lines()
                .nth(2)
                .unwrap()
                .split_whitespace()
                .nth(2)
                .unwrap()
                .strip_prefix("cost=")
                .unwrap();
            assert!(out.contains(&format!("-> {cost} N 32768 -> ")), "{out}");
        }
    }
    fs::write(path.join("input"), "n0 = a\nn1 = n0 * n0\noutputs = n1\n").unwrap();
    assert!(
        run(&["--optimize-zero", "input", "zero", "--extract-ms", "20"])
            .contains("extract_ms=20 visits=1")
    );
    for mode in ["--budget", "--budget-split"] {
        let out = run(&[mode, "input", mode, "v6", "5000", "--extract-ms", "0"]);
        assert!(
            out.contains("extract_ms=0 visits=1 truncated=1 truncation_rate=1.00000000"),
            "{out}"
        );
        let summary = fs::read_to_string(path.join(mode).join("summary.csv")).unwrap();
        assert!(summary.ends_with(",8192,0,1,1,1.00000000\n"), "{summary}");
    }
    let bad = Command::new(env!("CARGO_BIN_EXE_egraph"))
        .current_dir(&path)
        .args(["--optimize", "input", "bad", "--extract-ms", "-1"])
        .output()
        .unwrap();
    assert!(!bad.status.success() && !path.join("bad").exists());
    fs::remove_dir_all(path).unwrap();
}
