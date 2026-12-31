//! Choosing benchmark positions and dividing them without leaks.
//!
//! Games that meet anywhere in the opening stay in one split. Positions that
//! many games reach would tie everything together, so they link nothing and
//! are never chosen.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

/// Where a position may be used.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Training.
    Train,
    /// Choosing settings.
    Tune,
    /// Kept for one final test.
    Sealed,
}

impl Split {
    /// Every split with its share of the positions in percent.
    pub const SHARES: [(Self, usize); 3] =
        [(Self::Train, 70), (Self::Tune, 15), (Self::Sealed, 15)];
}

/// A position that could be chosen.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Moves played before it; also its index in [`Game::keys`].
    pub ply: usize,
    /// Kind of position to balance over.
    pub stratum: String,
}

/// One game.
#[derive(Clone, Debug)]
pub struct Game {
    /// Unique name.
    pub id: String,
    /// Kind of game. Each kind is divided into the splits on its own.
    pub class: String,
    /// Board, side to move and hands of each position, from the start.
    pub keys: Vec<String>,
    /// Positions that could be chosen.
    pub candidates: Vec<Candidate>,
}

/// A chosen position.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Pick {
    /// Index of the game.
    pub game: usize,
    /// Moves played before it.
    pub ply: usize,
    /// Smallest game index of its group.
    pub group: usize,
    /// Its split.
    pub split: Split,
}

/// Limits of the choice.
#[derive(Clone, Copy, Debug)]
pub struct Rules {
    /// Positions wanted.
    pub count: usize,
    /// A position in this many games is common.
    pub common: usize,
    /// Most positions of one game.
    pub per_game: usize,
    /// Fewest plies between two positions of one game.
    pub spacing: usize,
    /// Seed of the order.
    pub seed: u64,
}

/// SplitMix64 of FNV-1a: a fixed pseudo-random order that needs no state.
pub fn order(seed: u64, text: &str) -> u64 {
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64 ^ seed, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    let z = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn common_keys(games: &[Game], limit: usize) -> BTreeSet<&str> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for game in games {
        for key in game.keys.iter().collect::<BTreeSet<_>>() {
            *counts.entry(key).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(key, n)| (n >= limit).then_some(key))
        .collect()
}

/// The group of each game: the smallest index among the games it is linked to
/// through positions that are not common.
pub fn groups(games: &[Game], common: usize) -> Vec<usize> {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let shared = common_keys(games, common);
    let mut parent: Vec<usize> = (0..games.len()).collect();
    let mut owner: HashMap<&str, usize> = HashMap::new();
    for (i, game) in games.iter().enumerate() {
        for key in game.keys.iter().filter(|k| !shared.contains(k.as_str())) {
            let other = *owner.entry(key).or_insert(i);
            let (a, b) = (root(&mut parent, i), root(&mut parent, other));
            parent[a.max(b)] = a.min(b);
        }
    }
    (0..games.len()).map(|i| root(&mut parent, i)).collect()
}

/// Choose positions, evenly over the strata as far as the games allow, and
/// divide them by group. The result depends only on the arguments.
pub fn choose(games: &[Game], rules: Rules) -> Vec<Pick> {
    let shared = common_keys(games, rules.common);
    let groups = groups(games, rules.common);
    let mut strata: BTreeMap<&str, Vec<(u64, usize, usize)>> = BTreeMap::new();
    for (g, game) in games.iter().enumerate() {
        for c in &game.candidates {
            if !shared.contains(game.keys[c.ply].as_str()) {
                let rank = order(rules.seed, &format!("{}+{}", game.id, c.ply));
                strata.entry(&c.stratum).or_default().push((rank, g, c.ply));
            }
        }
    }
    for queue in strata.values_mut() {
        // Taken from the end.
        queue.sort_unstable_by(|a, b| b.cmp(a));
    }
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    let mut seen = BTreeSet::new();
    let mut per_game: HashMap<usize, Vec<usize>> = HashMap::new();
    while chosen.len() < rules.count && strata.values().any(|queue| !queue.is_empty()) {
        for queue in strata.values_mut() {
            while let Some((_, g, ply)) = queue.pop() {
                let taken = per_game.entry(g).or_default();
                if taken.len() < rules.per_game
                    && taken.iter().all(|&p| p.abs_diff(ply) >= rules.spacing)
                    && seen.insert(games[g].keys[ply].as_str())
                {
                    taken.push(ply);
                    chosen.push((g, ply));
                    break;
                }
            }
        }
    }
    chosen.truncate(rules.count);

    let mut sizes: BTreeMap<usize, usize> = BTreeMap::new();
    for &(g, _) in &chosen {
        *sizes.entry(groups[g]).or_default() += 1;
    }
    // A group counts as the kind of its first game. Large groups come first, so
    // that small ones can even out the shares.
    let mut by_size: Vec<_> = sizes.into_iter().collect();
    by_size.sort_by_key(|&(g, n)| (std::cmp::Reverse(n), order(rules.seed, &games[g].id)));
    let mut totals: BTreeMap<&str, usize> = BTreeMap::new();
    for &(g, n) in &by_size {
        *totals.entry(&games[g].class).or_default() += n;
    }
    let mut filled: BTreeMap<&str, [usize; 3]> = BTreeMap::new();
    let mut split_of = HashMap::new();
    for (group, size) in by_size {
        let class = games[group].class.as_str();
        let filled = filled.entry(class).or_default();
        let lacking =
            |i: usize| (Split::SHARES[i].1 * totals[class]) as i64 - 100 * filled[i] as i64;
        let i = (0..3)
            .max_by_key(|&i| (lacking(i), std::cmp::Reverse(i)))
            .unwrap_or(0);
        filled[i] += size;
        split_of.insert(group, Split::SHARES[i].0);
    }
    chosen
        .into_iter()
        .map(|(game, ply)| Pick {
            game,
            ply,
            group: groups[game],
            split: split_of[&groups[game]],
        })
        .collect()
}
