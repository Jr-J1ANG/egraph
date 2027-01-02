use std::{fs, process::Command};

#[test]
fn square_repeated_outputs_and_deadline() {
    let root = std::env::temp_dir().join(format!("egraph-budget-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("in");
    let raw = "n0 = a\nn1 = b\nn2 = n0 * n0\nn3 = n2 + n1\noutputs = n3, n2, n3\n";
    fs::write(&input, raw).unwrap();
    let run = |mode: &str, ms: &str| {
        Command::new(env!("CARGO_BIN_EXE_egraph"))
            .arg("--budget")
            .arg(&input)
            .arg(root.join(format!("{mode}-{ms}")))
            .args([mode, ms])
            .output()
            .unwrap()
    };
    assert!(run("v6", "0").status.success());
    assert_eq!(fs::read_to_string(root.join("v6-0/best.txt")).unwrap(), raw);
    assert!(!run("v6", "0").status.success());
    assert!(!run("unknown", "5000").status.success());
    {
        let m = "v6";
        let result = run(m, "5000");
        assert!(
            result.status.success(),
            "{:?}",
            String::from_utf8_lossy(&result.stderr)
        );
        let path = root.join(format!("{m}-5000"));
        assert!(
            fs::read_to_string(path.join("summary.csv"))
                .unwrap()
                .contains(",1,0,done,")
        );
        let best = fs::read_to_string(path.join("best.txt")).unwrap();
        let roots: Vec<_> = best
            .lines()
            .last()
            .unwrap()
            .strip_prefix("outputs = ")
            .unwrap()
            .split(", ")
            .collect();
        assert_eq!(roots.len(), 3);
        assert_eq!(roots[0], roots[2]);
        assert_ne!(roots[0], roots[1]);
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn v6_preserves_raw_at_zero_and_scores_at_the_requested_degree() {
    let dir = std::env::temp_dir().join(format!("egraph-v6-{}", std::process::id()));
    let src = "examples/input.txt";
    let bin = env!("CARGO_BIN_EXE_egraph");
    assert!(
        Command::new(bin)
            .args(["--budget-split", src])
            .arg(&dir)
            .args(["v6", "0"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert_eq!(
        fs::read(src).unwrap(),
        fs::read(dir.join("best.txt")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(dir.join("visits.csv"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    let score = |n: &str| {
        Command::new(bin)
            .args(["--score", src, n])
            .output()
            .unwrap()
    };
    let a = score("8192");
    let b = score("32768");
    assert!(a.status.success() && b.status.success());
    assert!(String::from_utf8(a.stdout).unwrap().contains("N=8192,"));
    assert!(String::from_utf8(b.stdout).unwrap().contains("N=32768,"));
    assert!(!score("8193").status.success());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn capped_phase1_reaches_search_and_audits_seeds() {
    let p = std::env::temp_dir().join(format!("egraph-split-{}", std::process::id()));
    fs::create_dir(&p).unwrap();
    for m in ["short", "v6"] {
        let d = p.join(m);
        let output = Command::new(env!("CARGO_BIN_EXE_egraph"))
            .args(["--budget-split", "examples/input.txt"])
            .arg(&d)
            .args([m, "2000"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{:?}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            fs::read_to_string(d.join("seeds.csv"))
                .unwrap()
                .lines()
                .count()
                > 1
        );
        let visits = fs::read_to_string(d.join("visits.csv")).unwrap();
        assert_eq!(visits.lines().count() > 1, m != "short");
        assert!(visits.lines().all(|line| line.split(',').count() == 16));
        assert!(
            fs::read_to_string(d.join("summary.csv"))
                .unwrap()
                .contains(",1,0,done,")
        );
    }
    fs::remove_dir_all(p).unwrap();
}

#[test]
fn shared_only_stops_before_phase1_and_preserves_root_slots() {
    let p = std::env::temp_dir().join(format!("egraph-share-{}", std::process::id()));
    fs::create_dir(&p).unwrap();
    let f = p.join("raw.txt");
    fs::write(
        &f,
        "n0 = a\nn1 = b\nn2 = n0 * n1\nn3 = n0 * n1\noutputs = n2, n3, n0\n",
    )
    .unwrap();
    let dest = p.join("output");
    let out = Command::new(env!("CARGO_BIN_EXE_egraph"))
        .arg("--budget-split")
        .arg(&f)
        .arg(&dest)
        .args(["shared", "1000"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stages = fs::read_to_string(dest.join("stages.csv")).unwrap();
    assert_eq!(stages.lines().count(), 2);
    assert!(stages.contains(",done,"));
    assert_eq!(
        fs::read_to_string(dest.join("seeds.csv"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    let best = fs::read_to_string(dest.join("best.txt")).unwrap();
    assert_eq!(best.matches(" * ").count(), 1);
    let roots: Vec<_> = best
        .lines()
        .last()
        .unwrap()
        .strip_prefix("outputs = ")
        .unwrap()
        .split(", ")
        .collect();
    assert_eq!(roots.len(), 3);
    assert_eq!(roots[0], roots[1]);
    assert_ne!(roots[0], roots[2]);
    fs::remove_dir_all(p).unwrap();
}
