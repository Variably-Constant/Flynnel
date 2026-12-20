//! `for_each_chunk_indexed_min_leaf` runs every caller's dispatch through
//! one function that is not generic, and each call still records the site
//! of the line that made it: two calls on two lines are two sites, each at
//! its own line of this file, and every item reaches the closure at its
//! own index.

use flynnel::JobPlan;
use flynnel::sched::call_site::registered_sites;
use flynnel::sched::par_iter::for_each_chunk_indexed_min_leaf;

fn fill(start: usize, chunk: &mut [u64]) {
    for (offset, slot) in chunk.iter_mut().enumerate() {
        *slot = (start + offset) as u64;
    }
}

#[test]
fn two_calls_on_two_lines_record_two_sites_at_those_lines() {
    let plan = JobPlan::new(0, 4_096);
    let mut first_items = vec![u64::MAX; 4_096];
    let mut second_items = vec![u64::MAX; 4_096];
    let first_line = line!() + 1;
    for_each_chunk_indexed_min_leaf(&plan, &mut first_items, 1, fill);
    let second_line = line!() + 1;
    for_each_chunk_indexed_min_leaf(&plan, &mut second_items, 1, fill);

    let lines: Vec<u32> = registered_sites()
        .iter()
        .filter(|record| record.location.file() == file!())
        .map(|record| record.location.line())
        .collect();
    for line in [first_line, second_line] {
        assert!(
            lines.contains(&line),
            "no site at line {line} of {}; the sites in this file are at lines {lines:?}",
            file!()
        );
    }
    for items in [&first_items, &second_items] {
        for (index, value) in items.iter().enumerate() {
            assert_eq!(*value, index as u64, "item {index} reached the closure at another index");
        }
    }
}
