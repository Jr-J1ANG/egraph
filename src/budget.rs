//! A single monotonic deadline across parsing, Phase 1 and all D searches.
//! Only the controller writes files. A killed child cannot corrupt a prior win.
use super::*;
use std::{
    io::{BufRead, BufReader},
    path::Path,
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::Instant,
};

type Outcome = Result<(), Box<dyn std::error::Error>>;
fn validate(mode: &str, split: bool) -> Result<(), String> {
    match mode {
        "v6" => Ok(()),
        "shared" | "short" if split => Ok(()),
        _ if split => Err("expected v6, shared or short".into()),
        _ => Err("mode must be v6".into()),
    }
}
fn mark(stage: &str, d: usize) -> io::Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "\n@stage {stage} {d}")?;
    out.flush()
}
fn offer(
    s: &Snapshot,
    prices: &CostTable,
    stage: &str,
    d: usize,
    best: &mut (f64, usize),
) -> Result<(), String> {
    let a = s.analysis();
    if (a.cost, a.md) >= *best {
        return Ok(());
    }
    let text = checked_text(s, prices)?;
    let mut out = io::stdout().lock();
    write!(
        out,
        "\n@budget {stage} {d} {} {} {}\n{text}",
        a.cost,
        a.md,
        text.len()
    )
    .and_then(|_| out.flush())
    .map_err(|e| e.to_string())?;
    *best = (a.cost, a.md);
    Ok(())
}

fn report_visit(stage: &str, d: usize, r: &egraph::phase2::Round) -> Result<bool, String> {
    let win = r.outcome == "committed";
    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "\n@visit {stage} {d} {} {} {} {} {} {} {} {} {} {} {} {} {}",
            r.before.len(),
            r.after.len(),
            u8::from(win),
            u8::from(r.stats.truncated),
            u8::from(r.outcome.starts_with("rejected")),
            r.seed,
            r.scope.len(),
            r.reason,
            r.select_ns,
            r.stats.search_ns,
            r.saturation_ns,
            r.start_cost,
            r.end_cost
        )
        .and_then(|_| out.flush())
        .map_err(|e| e.to_string())?;
    }
    Ok(win)
}
pub(super) fn worker(mode: &str, ms: Option<u64>, extract_ms: u64) -> Outcome {
    let clock = Instant::now();
    let split = ms.is_some();
    validate(mode, split)?;
    let parsed = ProgramDag::parse(&io::read_to_string(io::stdin())?)?;
    let src = parsed.to_dag()?;
    let limit = src.stats().md;
    let prices = CostTable::eva(limit, Alignment::Copy)?;
    let mut incumbent = (f64::INFINITY, usize::MAX);
    offer(
        &Snapshot::new(&src, &prices, limit)?,
        &prices,
        "shared",
        limit,
        &mut incumbent,
    )?;
    if mode == "shared" {
        mark("done", limit)?;
        return Ok(());
    }
    mark("phase1", limit)?;
    let (graph, root) = parsed.to_egraph()?;
    let cps = run_phase1_md_checkpoints(
        graph,
        root,
        ms.map(|ms| (clock, Duration::from_millis(ms) / 4)),
        |g, r, d| {
            let expr = egg::Extractor::new(g, cost::MinMdTreeCost).find_best(r).1;
            let seed = dag::Dag::from_recexpr(&expr);
            offer(
                &Snapshot::new(&seed, &prices, d)?,
                &prices,
                "phase1",
                d,
                &mut incumbent,
            )
        },
    )?;
    for d in *cps.keys().next().ok_or("missing checkpoint")?..=limit {
        mark("seed", d)?;
        let (_, (graph, root)) = cps.range(..=d).next_back().unwrap();
        let seed = dag::Dag::from_recexpr(
            &egg::Extractor::new(graph, cost::MinMdTreeCost)
                .find_best(*root)
                .1,
        );
        offer(
            &Snapshot::new(&seed, &prices, d)?,
            &prices,
            "seed",
            d,
            &mut incumbent,
        )?;
        if split {
            // Persist the exact structural input at this D for paired audits.
            let body = checked_text(&Snapshot::new(&seed, &prices, d)?, &prices)?;
            let mut out = io::stdout().lock();
            write!(out, "\n@budget checkpoint {d} 0 0 {}\n{body}", body.len())?;
            out.flush()?;
            if mode == "short" {
                continue;
            }
        }
        let mut active = 0;
        let mut stage = String::new();
        egraph::phase2::optimize_with_limit(
            graph.clone(),
            *root,
            &prices,
            d,
            Duration::from_millis(extract_ms),
            |e, dag, r| {
                if active != e {
                    active = e;
                    stage = format!("epoch{e}");
                    mark(&stage, d).map_err(|err| err.to_string())?;
                }
                if report_visit(&stage, d, r)? {
                    offer(
                        &Snapshot::new(dag, &prices, d)?,
                        &prices,
                        &stage,
                        d,
                        &mut incumbent,
                    )?;
                }
                Ok(())
            },
        )?;
    }
    mark("done", limit)?;
    Ok(())
}

#[derive(Clone, Debug)]
struct Event {
    stage: String,
    d: usize,
    cost: f64,
    md: usize,
    text: String,
}
enum Message {
    Stage(String, usize),
    Win(Event),
    Visit(String, bool),
}

// All notices start on new lines. The body counts bytes, including newlines.
// EOF halfway through a frame is possible at the deadline. Never promote it.
fn receive(mut reader: impl BufRead, tx: mpsc::Sender<Message>) -> io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 || !line.ends_with('\n') {
            return Ok(());
        }
        if !line.starts_with('@') {
            continue;
        }
        let bad = || io::Error::new(io::ErrorKind::InvalidData, "bad worker frame");
        let tokens: Vec<_> = line.split_whitespace().collect();
        let msg = match tokens.as_slice() {
            ["@visit", fields @ ..] if fields.len() == 15 => {
                Message::Visit(fields.join(","), fields[5] == "1")
            }
            ["@stage", stage, d] => {
                Message::Stage(stage.to_string(), d.parse().map_err(|_| bad())?)
            }
            ["@budget", stage, d, cost, md, len] => {
                let mut buf = vec![0u8; len.parse().map_err(|_| bad())?];
                if let Err(e) = reader.read_exact(&mut buf) {
                    if e.kind() == io::ErrorKind::UnexpectedEof {
                        return Ok(());
                    }
                    return Err(e);
                }
                Message::Win(Event {
                    stage: stage.to_string(),
                    d: d.parse().map_err(|_| bad())?,
                    cost: cost.parse().map_err(|_| bad())?,
                    md: md.parse().map_err(|_| bad())?,
                    text: String::from_utf8(buf).map_err(|_| bad())?,
                })
            }
            _ => return Err(bad()),
        };
        if tx.send(msg).is_err() {
            return Ok(());
        }
    }
}

pub(super) fn run(
    input: &str,
    out: &str,
    mode: &str,
    ms: u64,
    split: bool,
    extract_ms: u64,
) -> Outcome {
    let start = Instant::now();
    validate(mode, split)?;
    let budget = Duration::from_millis(ms);
    let cut = budget - (budget / 2).min(Duration::from_millis(5));
    let raw = fs::read_to_string(input)?;
    let src = ProgramDag::parse(&raw)?.to_dag()?;
    let limit = src.stats().md;
    let prices = CostTable::eva(limit, Alignment::Copy)?;
    let a = src.analyze(&prices)?;
    let path = Path::new(out);
    fs::create_dir(path)?;
    let mut wins = vec![(
        start.elapsed(),
        Event {
            stage: "raw".into(),
            d: limit,
            cost: a.cost,
            md: a.md,
            text: raw,
        },
    )];
    let mut stages = Vec::new();
    let mut visits = Vec::new();
    let mut cuts = Cuts::default();
    let mut seeds = Vec::new();

    let mut pid = 0;
    let mut killed = false;
    let mut complete = false;
    if start.elapsed() < cut {
        let mut child = Command::new(std::env::current_exe()?)
            .args(["--budget-worker", mode])
            .args(split.then(|| ms.to_string()))
            .arg("--extract-ms")
            .arg(extract_ms.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        pid = child.id();
        let bytes = wins[0].1.text.clone();
        let mut stdin = child.stdin.take().unwrap();
        let writer = thread::spawn(move || stdin.write_all(bytes.as_bytes()));
        let (tx, rx) = mpsc::channel();
        let reader = BufReader::new(child.stdout.take().unwrap());
        let pipe = thread::spawn(move || receive(reader, tx));
        while let Some(time) = cut.checked_sub(start.elapsed()) {
            let Ok(msg) = rx.recv_timeout(time) else {
                break;
            };
            let at = start.elapsed();
            if at > cut {
                break;
            }
            match msg {
                Message::Stage(stage, d) => {
                    complete = stage == "done";
                    stages.push((at, stage, d));
                    if complete {
                        break;
                    }
                }
                Message::Visit(row, truncated) => {
                    cuts.record(truncated);
                    if split {
                        visits.push((at, row));
                    }
                }
                Message::Win(e) if e.stage == "checkpoint" => seeds.push((at, e)),
                Message::Win(e) => {
                    let prev = &wins.last().unwrap().1;
                    if (e.cost, e.md) < (prev.cost, prev.md)
                        || (wins.len() == 1
                            && e.stage == "shared"
                            && (e.cost, e.md) == (prev.cost, prev.md))
                    {
                        wins.push((at, e))
                    }
                }
            }
        }
        drop(rx);
        if !complete && child.try_wait()?.is_none() && start.elapsed() >= cut {
            child.kill()?;
            killed = true;
        }
        let status = child.wait()?;
        let sent = writer.join().map_err(|_| "input writer panicked")?;
        pipe.join().map_err(|_| "frame reader panicked")??;
        if !killed {
            sent?;
            if !status.success() || (!complete && start.elapsed() < cut) {
                return Err(format!("unexpected worker exit: {status}").into());
            }
        }
    }
    let cleanup = start.elapsed().as_nanos();
    let (at, win) = wins.last().unwrap();
    fs::File::create_new(path.join("best.txt"))?.write_all(win.text.as_bytes())?;
    let delivered = start.elapsed();
    // Full audit is deliberately after delivery. Measure process exit separately.
    let mut events = fs::File::create_new(path.join("events.csv"))?;
    writeln!(events, "i,arrival_ns,stage,d,cost,md,file")?;
    for (i, (when, e)) in wins.iter().enumerate() {
        let file = format!("cand{i:03}.txt");
        fs::File::create_new(path.join(&file))?.write_all(e.text.as_bytes())?;
        writeln!(
            events,
            "{i},{},{},{},{},{},{file}",
            when.as_nanos(),
            e.stage,
            e.d,
            e.cost,
            e.md
        )?;
    }
    if split {
        let mut log = io::BufWriter::new(fs::File::create_new(path.join("visits.csv"))?);
        writeln!(
            log,
            "arrival_ns,stage,d,before,after,committed,truncated,rejected,seed,scope,reason,select_ns,search_ns,saturation_ns,start,end"
        )?;
        for (when, row) in visits {
            writeln!(log, "{},{row}", when.as_nanos())?
        }
        log.flush()?;
        let mut starts = fs::File::create_new(path.join("seeds.csv"))?;
        writeln!(starts, "arrival_ns,d,file")?;
        for (when, e) in seeds {
            let name = format!("seed{}.txt", e.d);
            fs::File::create_new(path.join(&name))?.write_all(e.text.as_bytes())?;
            writeln!(starts, "{},{},{name}", when.as_nanos(), e.d)?;
        }
    }
    let mut marks = fs::File::create_new(path.join("stages.csv"))?;
    writeln!(marks, "arrival_ns,stage,d")?;
    for (when, s, d) in &stages {
        writeln!(marks, "{},{s},{d}", when.as_nanos())?;
    }
    let (last_stage, last_d) = stages
        .last()
        .map(|(_, s, d)| (s.as_str(), *d))
        .unwrap_or(("startup", limit));
    let mut summary = fs::File::create_new(path.join("summary.csv"))?;
    writeln!(
        summary,
        "mode,budget_ms,cut_ns,worker_pid,complete,killed,last_stage,last_d,selected_ns,cleanup_ns,delivery_ns,late,cost,md,updates,source,d,n,extract_ms,visits,truncated,truncation_rate"
    )?;
    writeln!(
        summary,
        "{mode},{ms},{},{pid},{},{},{last_stage},{last_d},{},{cleanup},{},{},{},{},{},{},{},{},{extract_ms},{},{},{:.8}",
        cut.as_nanos(),
        u8::from(complete),
        u8::from(killed),
        at.as_nanos(),
        delivered.as_nanos(),
        u8::from(delivered > budget),
        win.cost,
        win.md,
        wins.len() - 1,
        win.stage,
        win.d,
        degree(&prices, win.md),
        cuts.visits,
        cuts.truncated,
        cuts.rate()
    )?;
    cuts.print(extract_ms);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_is_not_a_win() {
        let (tx, rx) = mpsc::channel();
        receive(
            &b"noise\n@budget shared 1 4 1 3\nabc\n@budget joint 1 2 1 3\nxy"[..],
            tx,
        )
        .unwrap();
        assert!(matches!(rx.recv().unwrap(),Message::Win(e) if e.text=="abc"));
        assert!(rx.recv().is_err());
    }
}
