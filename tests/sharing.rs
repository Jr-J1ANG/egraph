use egraph::dag::{Dag, DagKey};
use egraph::dag_parser::ProgramDag;
use egraph::snapshot::Snapshot;
use fhe_cost_model::{Alignment, Analytical, Bundle, CostTable, TableConfig, Unit};
fn graph(s: &str) -> Dag {
    ProgramDag::parse(s).unwrap().to_dag().unwrap()
}
fn prices(d: usize) -> CostTable {
    CostTable::analytical(TableConfig::new(16384, 1, d), Analytical::default()).unwrap()
}
const SHARED: &str = "a=a\nb=b\nc=c\np=a * b\nx=p * p\ny=p * c\noutputs=x,y,p,p";
#[test]
fn slots_and_demands() {
    let t = prices(5);
    let s = Snapshot::new(&graph(SHARED), &t, 3).unwrap();
    let a = s.analysis();
    let p = &a.nodes[3];
    assert_eq!(p.exports, [2, 3]);
    assert_eq!(p.consumers.len(), 2);
    assert!(p.consumers.iter().any(|e| e.parent == 4 && e.slots == 3));
    assert_eq!(p.demands.counts(), [(0, 2), (1, 2)]);
    assert_eq!(p.slack(3), Some(1));
    assert_eq!(a.mul, [2, 1, 0, 0, 0]);
    assert_eq!(a.switches, [1, 0, 0, 0, 0]);
    assert_eq!(
        a.cost,
        t.mul_cost(2).unwrap() + 2. * t.mul_cost(1).unwrap() + t.modswitch_cost(1).unwrap()
    );
}
#[test]
fn keep_explicit_input_and_order() {
    let d = graph("a=a\nb=b\nc=b * a\nd=a * b\ne=c * d\noutputs=c,d,c");
    let t = prices(1);
    assert_eq!(d.analyze(&t).unwrap().mul, [2]);
    assert_ne!(d.nodes()[2], d.nodes()[3]);
    let g = Snapshot::new(&d, &t, 1).unwrap();
    assert_eq!(g.dag().roots(), [2, 2, 2]);
    assert_eq!(g.source_map()[4], None);
    assert_eq!(g.dag().nodes()[2], DagKey::Mul(1, 0));
    assert_eq!(g.analysis().mul, [1]);
}
#[test]
fn calibration_and_zero_copy() {
    let csv = b"N,L,bundle_us,modswitch_us\n16384,2,1.125,0.75\n16384,3,2.5,1.25\n";
    let cal = |cfg| CostTable::calibrated(cfg, &csv[..], Bundle::Direct);
    assert!(cal(TableConfig::new(16384, 1, 3)).is_err());
    for (alignment, expected) in [(Alignment::Copy, 5.5), (Alignment::ZeroCopy, 4.75)] {
        let mut cfg = TableConfig::new(16384, 1, 2);
        cfg.alignment = alignment;
        let t = cal(cfg).unwrap();
        let g = Snapshot::new(&graph(SHARED), &t, 2).unwrap();
        assert_eq!(g.analysis().unit, Unit::Microseconds);
        assert_eq!(g.analysis().cost, expected);
    }
}
#[test]
fn depth_edges_and_unsupported() {
    let t = prices(0);
    let g = Snapshot::new(&graph("a=a\nb=a + a\noutputs=b,a"), &t, 0).unwrap();
    assert_eq!(g.analysis().cost, 0.);
    assert!(graph("a=1\noutput=a").analyze(&t).is_err());
    let mut s = "n0=a\n".to_string();
    for i in 0..12 {
        s += &format!("n{}=n{i} * n0\n", i + 1);
    }
    s += "outputs=n12,n0";
    let d = graph(&s);
    let t = prices(15);
    let g = Snapshot::new(&d, &t, 14).unwrap();
    assert_eq!(g.analysis().md, 12);
    assert_eq!(&g.analysis().mul[..12], &[1; 12]);
    assert_eq!(&g.analysis().switches[..12], &[1; 12]);
    assert!(d.analyze(&prices(11)).is_err());
    assert!(Snapshot::new(&d, &t, 11).is_err());
}
