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
