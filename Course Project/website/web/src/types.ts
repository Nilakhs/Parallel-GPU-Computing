// API contract (DESIGN_WEB 12.2 and 13). Fixtures in src/fixtures/ are saved from the live API (S3).
export type Para = { lead: string | null; text: string };
export type Label = { id: string; words: string };
export type Column = { name: string; numeric: boolean; code: boolean };
export type Table = { key: string; columns: Column[]; rows: string[][] };
export type PlotlyTrace = {
  type?: string;
  x?: number[] | string[];
  y?: number[] | string[];
  base?: number[];
  text?: string[];
  hovertext?: string[];
  cells?: { values?: (string[] | number[])[] };
  marker?: { color?: string | string[]; line?: { width?: number[]; color?: string[] } };
};
export type PlotlyFrame = { name: string; data: PlotlyTrace[]; layout?: object };
export type Figure = {
  data: PlotlyTrace[];
  layout: { annotations?: { text?: string }[]; shapes?: object[]; title?: { text?: string } };
  frames?: PlotlyFrame[];
};
export type Card = {
  key: string; kind: "card" | "highlight" | "note"; title?: string; label?: Label | null;
  body: Para[]; tables: Table[]; chart?: Figure | null; limits?: string | null;
};
export type NavItem = { to: string | null; title: string; text: string };
export type Home = { doc_title: string; title: string; problem: Para; link: { to: string; text: string }; cards: Card[]; nav: NavItem[] };

export type AnimationData = {
  key: string;
  figure: Figure;
  times: string[];
  heads: string[];
  captions: string[][];
  tables: { title: string; table: Table }[];
};

export type SchedulerTab = {
  id: string;
  name: string;
  rule: string;
  notes: string[];
  runtime: string;
  label: Label;
  animation: AnimationData;
};

export type SchedulersResponse = {
  doc_title: string;
  title: string;
  example: Card;
  toggle: string;
  tabs: SchedulerTab[];
  compare: {
    name: string;
    policies: { id: string; name: string }[];
    a: string;
    b: string;
    first: string;
    second: string;
    runtime: string;
    label: Label;
  };
  cards: Card[];
};

export type ReplayConfig = {
  seeds: number[];
  policies: { id: string; name: string }[];
  default: string[];
  max: number;
  seed_label: string;
  policy_label: string;
  empty: string;
};

export type Lab = {
  doc_title: string;
  title: string;
  intro: string;
  cards: Card[];
  replay?: ReplayConfig;
  first: Card;
};

export type Results = { home: Home; lab: Lab };

export type Policy = { id: string; name: string; rule: string };
export type Limits = { jobs: number; servers: number; gpus_per_server: number; job_gpus: number; duration_s: number; user_chars: number; seconds: number };
export type JobIn = { id: string; user: string; arrival: number; ngpu: number; duration: number };
export type SimText = { doc_title: string; site: string; nav: { to: string; text: string }[]; title: string; intro: string; label: Label; words: Record<string, string> };
export type Setup = { text: SimText; policies: Policy[]; limits: Limits; example: JobIn[] };
export type JobRec = {
  id: string; user: string; arrival: number; start: number; end: number; ngpu: number; gpus: number[];
  pred: number; dur: number; wait: number; jct: number;
};
export type SimOut = { n_gpus: number; records: JobRec[]; rejected: { id: string; reason: string }[]; means: { jct: number; wait: number } };
export type SimIn = { servers: number; gpus_per_server: number; policy: string; jobs: JobIn[] };
