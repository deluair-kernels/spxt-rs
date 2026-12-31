//! Time the library call independently of input and process startup.
#![forbid(unsafe_code)]
use spxt_core::chain::chain_fe_sar;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string("panel.csv")?;
    let count = raw.len() / 40;
    let (mut x, mut y) = (Vec::with_capacity(count), Vec::with_capacity(count));
    let mut n = 0;
    let mut last = 0;
    let mut periods = None;
    for line in raw.lines().skip(1) {
        let mut row = line.split(',');
        let id = row.next().ok_or("id")?.parse::<usize>()?;
        let time = row.next().ok_or("time")?.parse::<usize>()?;
        if id == n + 1 {
            if n > 0 && *periods.get_or_insert(last) != last {
                return Err("unbalanced panel".into());
            }
            n = id;
            last = 0;
        }
        if id != n || id == 0 || time != last + 1 {
            return Err("bad order".into());
        }
        last = time;
        y.push(row.next().ok_or("y")?.parse()?);
        x.push(row.next().ok_or("x")?.parse()?);
    }
    if periods != Some(last) {
        return Err("unbalanced panel".into());
    }
    let start = Instant::now();
    let fit = chain_fe_sar(n, &y, &x)?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    println!("{ms} {} {} {}", fit.beta, fit.rho, y.len());
    Ok(())
}
