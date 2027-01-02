use egraph::dag_parser::ProgramDag;
use std::{fs, process::Command};
#[test]
fn both_alignments_and_fresh_paths() {
    let dir = std::env::temp_dir().join(format!("v6-cli-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let src = dir.join("in");
    let raw = "n0 = a\nn1 = b\nn2 = n0 * n0\nn3 = n1 + n2\noutputs = n3, n2, n3, n0\n";
    fs::write(&src, raw).unwrap();
    for mode in ["--optimize", "--optimize-zero"] {
        let dst = dir.join(mode);
        let run = || {
            Command::new(env!("CARGO_BIN_EXE_egraph"))
                .arg(mode)
                .arg(&src)
                .arg(&dst)
                .output()
                .unwrap()
        };
        let out = run();
        assert!(out.status.success(), "{:?}", out);
        let text = fs::read_to_string(&dst).unwrap();
        let dag = ProgramDag::parse(&text).unwrap().to_dag().unwrap();
        assert_eq!(dag.stats().md, 1);
        assert_eq!(dag.roots().len(), 4);
        assert_eq!(dag.roots()[0], dag.roots()[2]);
        assert_ne!(dag.roots()[0], dag.roots()[1]);
        assert!(!run().status.success());
        assert_eq!(fs::read_to_string(&dst).unwrap(), text);
    }
    assert_eq!(fs::read_to_string(&src).unwrap(), raw);
    fs::remove_dir_all(&dir).unwrap();
}
