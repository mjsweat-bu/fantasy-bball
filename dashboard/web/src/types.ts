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
  no_game: string[];
  compared: ComparedLineup[];
  categories: { cat: Cat; me: number; opp: number; p_win: number }[];
  unknown_avail: string[];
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
  drop: string;
  drop_games_lost: number;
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
  team_name: string;
  abbrev: string;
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
  pool: number[][];                    // every player with 5+ games this season: z by category
  players: TradePlayer[];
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
