PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS experiment_config(
  id INTEGER PRIMARY KEY CHECK(id=1), experiment TEXT NOT NULL, source TEXT NOT NULL,
  design TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS experiment_assignment(
  id INTEGER PRIMARY KEY, reviewer TEXT NOT NULL, case_id TEXT NOT NULL, block_id INTEGER NOT NULL,
  arm TEXT NOT NULL CHECK(arm IN ('A','B')), position INTEGER NOT NULL,
  assisted INTEGER NOT NULL CHECK(assisted IN (0,1)), risk TEXT, kind TEXT, amount REAL,
  complexity TEXT, target TEXT NOT NULL, UNIQUE(reviewer, case_id), UNIQUE(reviewer, position)
);
CREATE TABLE IF NOT EXISTS experiment_exposure(
  assignment_id INTEGER PRIMARY KEY REFERENCES experiment_assignment(id), opened REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS review_events(
  id INTEGER PRIMARY KEY, assignment_id INTEGER NOT NULL REFERENCES experiment_exposure(assignment_id),
  event TEXT NOT NULL, event_time REAL NOT NULL, UNIQUE(assignment_id, event)
);
CREATE TABLE IF NOT EXISTS review_outcomes(
  assignment_id INTEGER PRIMARY KEY REFERENCES experiment_exposure(assignment_id),
  submitted REAL NOT NULL, seconds REAL NOT NULL CHECK(seconds>=0), timed_out INTEGER NOT NULL,
  action TEXT NOT NULL CHECK(action IN ('clear','review','escalate')), notes TEXT NOT NULL,
  suggestion TEXT, override_reason TEXT, edited INTEGER
);
CREATE TABLE IF NOT EXISTS agent_tool_logs(
  case_id TEXT, strategy TEXT, step INTEGER, tool TEXT, status TEXT, evidence_id TEXT,
  PRIMARY KEY(case_id, strategy, step)
);
CREATE TABLE IF NOT EXISTS llm_usage_logs(
  case_id TEXT, strategy TEXT, call INTEGER, model TEXT, status TEXT, ms REAL,
  input_tokens INTEGER, output_tokens INTEGER, cost REAL,
  PRIMARY KEY(case_id, strategy, call)
);
CREATE TABLE IF NOT EXISTS experiment_metrics(
  name TEXT PRIMARY KEY, payload TEXT NOT NULL, calculated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_results(
  case_id TEXT, strategy TEXT, split TEXT, payload TEXT NOT NULL,
  PRIMARY KEY(case_id, strategy)
);
-- Aggregate first so event and token joins cannot multiply review counts.
CREATE VIEW IF NOT EXISTS review_facts AS
WITH events AS (
 SELECT assignment_id, MAX(event='evidence') AS evidence, MAX(event='assist') AS viewed
 FROM review_events GROUP BY assignment_id
)
SELECT a.*, x.opened, o.submitted, o.seconds, o.timed_out, o.action, o.suggestion,
       o.override_reason, o.edited, COALESCE(e.evidence,0) AS evidence, COALESCE(e.viewed,0) AS viewed,
       CASE WHEN o.action IS NOT NULL THEN CAST(o.action=a.target AS INTEGER) END AS correct,
       CAST(a.target='escalate' AS INTEGER) AS high_risk,
       CASE WHEN a.target='escalate' THEN CAST(o.action='clear' AS INTEGER) END AS unsafe,
       CAST(o.action<>o.suggestion AS INTEGER) AS overridden
FROM experiment_assignment a LEFT JOIN experiment_exposure x ON x.assignment_id=a.id
LEFT JOIN review_outcomes o ON a.id=o.assignment_id LEFT JOIN events e ON a.id=e.assignment_id;
