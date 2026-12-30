// Shapes returned by dashboard/api/app.py.

export type Cat = "PTS" | "REB" | "AST" | "3PM" | "STL" | "BLK" | "TO" | "FG%" | "FT%";
export const CATS: Cat[] = ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TO", "FG%", "FT%"];

export interface LineupPlayer {
  name: string;
  pos: string[];
  status: string;
  p_play: number;
  now: string;                 // slot on ESPN for that day (BE = bench)
  start: string | null;        // recommended slot, null = bench
  lock: boolean;               // starts in every lineup tied with the best
  tossup: boolean;             // starts in some of them
  game: { tip: string; opp: string; home: boolean };
  line: Record<Cat | "FGA" | "FTA", number>;   // projected per game
  z9: number;
  p_win_with: number;
  p_win_without: number;
  if_out: string[];
  // per-category P(win) of the best lineup with / without him; absent in static files built before this
  cats_with?: Record<Cat, number>;
  cats_without?: Record<Cat, number>;
  would_bench?: string[];      // bench players only: who he'd replace in the recommended lineup
}

export interface ComparedLineup {
  label: string;
  starters: number;
  p_win: number;
  exp_cats: number;
  diff: number;
  se: number;
  names: string[];
  per_cat: Record<Cat, number>;
}

/** Which player lines the API used: the served ML model, or the ESPN blend (by request or as a fallback). */
export interface ProjSource {
  requested: "model" | "blend";
  used: "model" | "blend";
  version: string | null;
  fallback: string | null;
  note: string;
}

export interface LineupResponse {
  generated_at: string;
  sims: number;
  date: string;
  scoring_period: number;
  matchup: {
    period: number;
    me: string;
    opp: string;
    first_day: string;
    last_day: string;
    live: boolean;
    score: null | { me: Record<Cat, number>; opp: Record<Cat, number>; w: number; l: number; t: number };
  };
  recommended: { p_win: number; exp_cats: number; lineup: { slot: string; name: string }[] };
  current_p_win: number | null;
  moves: { start: string[]; bench: string[] };
  players: LineupPlayer[];
  not_counted: string[];
  locked: string[];
  locked_starters?: { slot: string; name: string }[];   // game tipped while in an active slot: holds it (absent in older files)
  no_slot?: string[];                                   // a game to come, but every slot he fits is locked (absent in older files)
  no_game: string[];
  compared: ComparedLineup[];
  categories: { cat: Cat; me: number; opp: number; p_win: number }[];
  unknown_avail: string[];
  proj_source?: ProjSource; // absent in static files built before the model shipped
  blend_players?: string[];
}

export interface ScheduleRow {
  game_date: string;
  scoring_period: number;
  matchup_period: number;
  nba_games: number;
  player_id: number;
  player_name: string;
  lineup_slot: string;
  injury_status: string | null;
  pro_team: string | null;
  as_of: string;
  opponent: string | null;
  is_home: boolean | null;
  is_back_to_back: boolean | null;
}

export interface FormRow {
  player_id: number;
  player_name: string;
  injury_status: string | null;
  game_date: string;
  team: string;
  opponent: string;
  is_home: boolean;
  result: string | null;
  minutes: number;
  pts: number; reb: number; ast: number; stl: number; blk: number; tov: number;
  fg3m: number; fgm: number; fga: number; ftm: number; fta: number;
}

export interface Pickup {
  add: string;
  add_tag: string;
  add_team: string;
  drop: string | null;                 // null: nobody has to go
  to_ir: string | null;                // he's out and moves to an open IR slot instead
  drop_games_lost: number;
  future?: number;                     // value after this season gained (+) or given up (-)
  when: string;
  by: string | null;
  win: number;
  d_win: number;
  d_cats: number;
  games_left: number;
  starts_today: boolean;
  helps: string[];
}

export interface WaiverResponse {
  reason?: string;
  win?: number;
  roster_win?: number;
  opponent?: string;
  matchup_period?: number;
  acq_note?: string;
  pickups: Pickup[];
}

export interface Team {
  team_id: number;
  team_name: string;                  // owner label, "First L." (never the ESPN team name)
  abbrev: string | null;              // owner initials
  wins: number;
  losses: number;
  ties: number;
  playoff_seed: number | null;
}

export interface TeamsResponse {
  default: number;
  season: number;
  teams: Team[];
}

export interface Day {
  date: string;
  sp: number;
  mp: number;
  nbaGames: number;
  mine: number;          // my healthy players with a game
}

/** /api/player-map: every player this season (league-wide), per-game lines by window. */
export type MapWindowKey = "career" | "season" | "last15" | "last5" | "last3";

export interface MapLine {
  gp: number;
  min: number | null;
  pts: number | null; reb: number | null; ast: number | null; fg3m: number | null;
  stl: number | null; blk: number | null; tov: number | null;
  fg_pct: number | null;       // summed makes / summed attempts over the window
  ft_pct: number | null;
}

export interface MapPlayer {
  nba_player_id: number;
  espn_player_id: number | null;
  player_name: string;
  nba_team: string | null;
  positions: string[];          // ESPN eligibility, of PG SG SF PF C
  fantasy_team_id: number | null;   // null = free agent
  stats: Partial<Record<MapWindowKey, MapLine>>;
}

export interface PlayerMapResponse {
  season: number;
  roster_as_of: string | null;
  windows: { key: MapWindowKey; label: string }[];
  players: MapPlayer[];
}

/** /api/trade-values: every rostered player and every free agent who has played this season (league-wide). */
export interface DynastyYear { age: number; g: number; z: number[] }

export interface TradePlayer {
  espn_player_id: number;
  nba_player_id: number | null;
  player_name: string;
  nba_team: string | null;
  positions: string[];
  fantasy_team_id: number | null;     // null = free agent
  injury_status: string | null;
  espn_rating: number | null;         // ESPN player rater, season so far
  adp: number | null;                 // ESPN average draft position (undrafted: about 140)
  pct_owned: number | null;           // percent of ESPN leagues that roster him
  franchise?: boolean;                   // never offered as a drop (analysis/dynasty.py)
  future?: number;                    // value above replacement after this season, prospects' minimum included
  gp: number;                         // games this season
  age: number | null;
  games_share: number | null;         // Model.durability: expected share of games
  gp_rate_3y: number | null;          // own games/82 over the last 3 full seasons
  now: number[] | null;               // this season's z by category (5+ games), in `cats` order
  talent: number[] | null;            // Model.talent as z by category
  dynasty: DynastyYear[] | null;      // this season + 4
}

export interface TradeValuesResponse {
  season: number;
  years: number[];
  cats: Cat[];                         // order of every z vector
  pool_size: number;
  roster_as_of: string | null;
  games_through: string | null;
  ages_missing: number;
  roster_limit: number | null;         // roster spots per team (ESPN lineup slots incl. bench and IR)
  trade_deadline?: string | null;      // ISO time; null = the league has none
  pool: number[][];                    // every player with 5+ games this season: z by category
  players: TradePlayer[];
  similar?: SimilarPayload;            // absent in a trade_values.json from before it existed
}

/** Lookalikes by category shape (analysis/similar_players.py), keyed by ESPN player id. */
export interface SimilarPayload {
  version: string | null;              // projection model version
  note: string | null;                 // why there are none (projections missing or stale)
  min_match: number;
  players: Record<string, {
    rank: number;                      // by projected 9-category value, 1 = best
    value: number;
    z: number[];                       // in the response's `cats` order
    like: [number, number][];          // [ESPN id, match], best first
    nearest: [number, number] | null;
  }>;
}

export interface TradeSimTeam {
  p_playoffs: number;
  p_title: number;
  final_wins: number;
  exp_cats_won: number;               // per remaining regular-season week
  cats: Record<Cat, number>;          // P(win the category) per week
}

export interface TradeSimMode {
  as_is: { me: TradeSimTeam; partner: TradeSimTeam };
  trade: { me: TradeSimTeam; partner: TradeSimTeam };
  dropped: { me: string[]; partner: string[] };
  added: { me: string[]; partner: string[] };
  left_out: string[];
}

/** POST /api/trade-sim: rest-of-season league simulation, as is vs the trade. */
export interface TradeSimResponse {
  team: number;
  partner: number;
  sims: number;
  targets: Cat[];
  seconds: number;
  weeks: [number, number];
  note: string;
  give: string[];
  get: string[];
  drop: string[];
  modes: Partial<Record<"talent" | "form", TradeSimMode>>;
}

/** /api/league: the League page ("state of the league"), one league-wide payload. Managers (not teams) carry
 * records across seasons; `manager` fields are LeagueManager ids. Category numbers are 2022 on. */
export type LeagueCats = Record<Cat, number | null>;
export interface WLT { w: number; l: number; t: number }

export interface LeagueManager {
  id: number;
  name: string;                       // owner label, "First L." (fbb.owners); the dashboard never shows team names
  team_name: string;                  // the same owner label (kept so every panel reads one field)
  abbrev: string | null;              // owner initials
  team_id: number | null;             // this season's team; null = no longer in the league
  active: boolean;
  co_owners: string[];                // this season, as owner labels
  seasons: number[];
}

export interface LeagueSeason {
  season: number;
  format: "points" | "categories";
  teams: number | null;
  regular_weeks: number | null;
  playoff_teams: number | null;
  finished: boolean;
  void_games: number;                 // games left out: no stats on either side
  playoffs_played: boolean;           // false: ESPN's final ranks just follow the seeds (2020); only the title counts
}

export interface LeagueSide {
  team_id: number;
  manager: number | null;
  team_name: string | null;
  w: number | null;
  l: number | null;
  t: number | null;
  seed: number | null;
  cats: LeagueCats | null;            // this week so far; null before any stats
}

export interface Meeting { season: number; week: number; result: "W" | "L" | "T"; stage: string; score: string }

export interface LeagueMatchup {
  matchup_id: number;
  stage: "regular" | "playoff" | "consolation";
  status: string;
  score: { home: number | null; away: number | null; ties: number | null };
  home: LeagueSide;
  away: LeagueSide;
  h2h: (WLT & { last: Meeting }) | null;   // all-time, from the home manager's side
}

export interface StandingRow extends WLT {
  team_id: number;
  manager: number;
  team_name: string;
  abbrev: string | null;
  seed: number | null;
  cat_w: number; cat_l: number; cat_t: number;
  ap_w: number; ap_l: number; ap_t: number;  // all-play: every week against every other team
  exp_w: number | null;
  luck: number | null;                       // wins (ties as half) minus all-play expected wins
  streak: string | null;                     // "W3"
  cats: LeagueCats | null;                   // per-week average (FG%/FT% from makes and attempts)
  ranks: LeagueCats | null;                  // 1 = best (TO: fewest)
}

export interface AllTimeRow extends WLT {
  manager: number;
  seasons: number;
  pct: number | null;
  playoff: WLT;
  cat_w: number; cat_l: number; cat_t: number;
  cat_pct: number | null;
  playoffs: number;
  finals: number;
  titles: number;
  title_seasons: number[];
  best_finish: number | null;
  luck: number | null;
  sweeps: number;
  swept: number;
  moves: number;
  trades: number;
  faab: number;
  moves_season: number | null;
  trades_season: number | null;
}

export interface Finish { manager: number; season: number; rank: number | null; seed: number | null; provisional: boolean }

export interface HeadToHead extends WLT {
  a: number;
  b: number;                          // a < b; numbers are a's side
  cat_games: number;
  cat_w: number; cat_l: number; cat_t: number;
  playoff: WLT;
  last: Meeting;
}

export interface GameRef {
  season: number; week: number; stage: string;
  winner: number | null; loser: number | null;
  winner_team: string; loser_team: string;
  score: string;
}

export interface StreakRec {
  kind: "W" | "L"; manager: number; length: number;
  from: { season: number; week: number }; to: { season: number; week: number }; active: boolean;
}

export interface LeagueRecords {
  blowouts: (GameRef & { margin: number })[];
  closest: (GameRef & { cat: Cat; winner_value: number; loser_value: number; rel: number })[];
  streaks: { win: StreakRec[]; loss: StreakRec[] };
  week_highs: Record<Cat, { value: number; manager: number | null; team: string; season: number; week: number }[]>;
  season_cats: { manager: number; team: string; season: number; w: number; l: number; t: number; weeks: number; pct: number }[];
}

export interface BenchManager { manager: number; weeks_lost: number; games_left: number; weeks: number; season_weeks_lost: number; season_games_left: number }
export interface BenchWeek { season: number; week: number; manager: number; opp: number | null; team: string; opp_team: string; score: string; with_bench: string; games_left: number }

export interface LeagueResponse {
  season: number;
  week: number | null;
  regular_weeks: number | null;
  as_of: string | null;
  is_categories: boolean;
  seasons: LeagueSeason[];
  managers: LeagueManager[];
  this_week: { week: number | null; playoffs: boolean; matchups: LeagueMatchup[] };
  standings: StandingRow[];
  all_time: AllTimeRow[];
  finishes: Finish[];
  h2h: HeadToHead[];
  records: LeagueRecords;
  bench: { managers: BenchManager[]; weeks: BenchWeek[] };
}

// ---- Model health (/api/model-health, analysis/model_health.py)
/** compare_frame metrics, all lower-is-better: P(plays) log loss / Brier, minutes MAE, Poisson deviance per stat. */
export type HealthMetrics = Record<string, number | null>;
export interface HealthWindow {
  week: number | null;           // ESPN matchup period (null: a 7-day fallback bucket)
  start: string;                 // first / last day scored
  end: string;
  first_day: string;             // the week's first / last NBA game day
  last_day: string;
  complete: boolean;             // every game day of the week scored
  version: string;               // the champion's registry version ("3")
  rows: number;
  played: number;
  metrics: { model: HealthMetrics; v0: HealthMetrics | null; diff: HealthMetrics | null };
}
/** better / worse: the whole likely range is on one side of zero. */
export type Verdict = "better" | "close" | "worse";
/** Percent less error than the old formula (v0): positive = the projections are better. lo / hi: the likely (95%) range,
 *  null while there are too few days for one. */
export interface Gain { gain: number; lo: number | null; hi: number | null; verdict: Verdict }
/** The live projections against v0 on players projected for min_minutes+ (analysis/model_health.py season_scorecard). */
export interface Scorecard {
  overall: Gain;                       // the nine categories' average
  items: Record<string, Gain & { model?: number; v0?: number }>;   // play, minutes (with the average misses), pts ... tov
  player_games: number;
  days: number;
  version: string;
  min_minutes: number;
  start: string;
  end: string;
  weeks: (Gain & { week: number | null; start: string; end: string; complete: boolean; player_games: number })[];
  tested: {                            // the same on the season the version was tested on (null: not measured)
    season: number; since: string; player_games: number; final_test: number;
    overall: { gain: number; lo: number; hi: number }; items: Record<string, number>;
  } | null;
}
export interface ModelHealthResponse {
  similar?: SimilarHealth;             // absent in a model_health.json from before it existed
  as_of: string;
  first_date: string | null;
  last_date: string | null;
  version: string | null;
  metrics: string[];
  windows: HealthWindow[];
  retrain: { flag: boolean; metrics: string[]; weeks: (number | null)[]; rule: string };
  scorecard?: Scorecard | null;        // null: v0 wasn't served
  source: string | null;
  note: string | null;
}

/** /api/breakouts: free agents whose role may grow over the next `horizon` days (src/fbb/ml/breakout.py). */
export interface BreakoutPlayer {
  espn_player_id: number;
  nba_player_id: number;
  player_name: string;
  team: string;
  positions: string | null;            // "PG,SG"
  injury_status: string | null;
  chance: number;
  td_minutes: number;
  l5_minutes: number;
  td_z: number;                        // per-game 9-category value, on last season's scale
  l5_z: number;
  n_td: number;
  teammates_out: string | null;
}

/** rank: by 5-year value above replacement among all players (null = none). */
export interface LongTerm { age: number | null; rank: number | null }
export interface StashPlayer extends LongTerm {
  espn_player_id: number;
  nba_player_id: number | null;
  player_name: string;
  nba_team: string | null;
  positions: string | null;
  injury_status: string | null;
}

/** One finished list a week: how many of its top players broke out. */
export interface BreakoutList { date: string; n: number; grew: number; useful: number; expected: number; last5_grew: number; all_n: number; all_grew: number; names: string[] }

export interface BreakoutResponse {
  as_of: string | null;
  horizon: number;
  top: number;
  tested: { grew: number; useful: number; last5: number; random: number; lasting?: { ages: string; share: number }[] };   // lasting: still useful two seasons later
  players: BreakoutPlayer[];
  track_note: string | null;           // why the past lists couldn't be graded
  track: {
    lists: BreakoutList[];
    total: Omit<BreakoutList, "date" | "names"> | null;
    open?: { date: string; n: number; played: number; on_pace: number; ready: string }[];  // lists not graded yet
    flag?: boolean;                    // under half the expected breakouts, after flag_lists lists
    flag_lists?: number;
    next_grade: string | null;
  } | null;
  /** Dynasty side (analysis/dynasty.py): the listed players' value beyond this season, and the best free agents by it. */
  long_term?: { players: Record<string, LongTerm>; stash: StashPlayer[] } | null;
  /** Projected z by category: every projected player (replacement level) and each listed one. */
  fit?: { pool_size: number; pool: number[][]; players: Record<string, number[]> } | null;
  note: string | null;
}

/** /api/model-health `similar`: weekly check that Similar players' lookalikes stay alike (analysis/similar_health.py). */
export interface SimilarHealth {
  windows: { date: string; stars: number; alike: number; position: number; source: string }[];
  flag: boolean;
  flag_below: number;
  tested: { alike: number; position: number; low: number };
  horizon: number;
  next: string | null;
  note: string | null;
}

/** /api/roster: is each player worth his spot, and who would be better in it (analysis/roster_report.py). Per team. */
export type RosterTag = "Swap" | "Stream" | "Hold" | "Watch" | "Keep" | "Injured";
/** z9: sum of the nine per-game z-scores on this season's scale; z: by category, CATS order. */
export interface RosterWindow { z9: number; z: number[]; gp: number | null; since?: number }

export interface RosterPlayer {
  id: number;                          // ESPN player id, key into `people`
  slot: string;
  tag: RosterTag;
  why: "ir" | "ir_over" | "to_ir" | "franchise" | "slump_franchise" | "swap" | "stream" | "dynasty" | "replaceable" | "slump" | "best_option" | "no_matchup";
  windows: Record<"last10" | "season" | "last_season" | "career" | "proj", RosterWindow | null>;
  trend: number | null;                // last 10 minus season (15+ games)
  l10_from: string | null;             // date of the oldest of the last 10
  minutes: number | null;
  l10_minutes: number | null;
  long_term_rank: number | null;       // by 5-year value above replacement; null = none
  future: number;                      // value above replacement after this season (a rostered prospect has a minimum)
  owned: number | null;                // % of ESPN leagues that roster him
  franchise: boolean;                  // never suggested as a drop: top by 5-year value, or on a roster nearly everywhere
  piece: boolean;                      // not one, but worth keeping: enough value after this season to trade later
  prospect: boolean;                   // 22 or younger, or too few games to judge
  games: number;                       // in these matchups
  starts: number;                      // of them in the best lineup
  options: { id: number; gain: number; cats: Record<Cat, number> }[];   // gain: expected category wins per matchup
  best: { id: number; gain: number } | null;                             // his replacement in the moves, else the best one left after them
  similar_free: { id: number; match: number; gain: number | null }[];
  similar_owned: { id: number; match: number }[];
}

export interface RosterPerson {
  nba_player_id: number | null;
  player_name: string;
  nba_team: string | null;
  positions: string | null;
  fantasy_team_id: number | null;
  injury_status: string | null;
  roster_status: string | null;        // FREEAGENT, WAIVERS, ONTEAM
  value: number | null;                // projected z9
}

export interface RosterResponse {
  season: number;
  team: number;
  model: string | null;
  note: string | null;                 // why there is no report (projections missing or stale)
  as_of: string | null;
  settings: { swap: number; watch: number; stream: number; slump: number; stream_pick: number; franchise_rank: number; franchise_owned: number; trade_piece: number; prospect_age: number };
  tested: { note: string } | null;     // what the replay of past seasons found
  matchups: { period: number; opp_team: number; first_day: string; last_day: string }[];
  odds: { cats: number; cats_after: number; now: Record<Cat, number>; after: Record<Cat, number> } | null;
  players: RosterPlayer[];
  moves: { drop: number | null; ir: boolean; add: number; gain: number; date: string; future: number }[];   // in order, one a day; drop null = an open spot; ir: he goes to an open IR slot; future: value after this season gained or lost
  price?: number;                      // categories a matchup a move must gain per point of future value given up; rises late in the season
  trade_deadline?: string | null;
  stream: { drop: number | null; ir: boolean; gain: number; net: number; future: number; adds: number; picks: { date: string; id: number }[] } | null;
  people: Record<string, RosterPerson>;
}
