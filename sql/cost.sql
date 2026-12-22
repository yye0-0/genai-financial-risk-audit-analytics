WITH tools AS (
 SELECT case_id, strategy, COUNT(*) AS calls, SUM(status<>'available') AS unavailable
 FROM agent_tool_logs GROUP BY case_id, strategy
), usage AS (
 SELECT case_id, strategy, COUNT(*) AS requests, SUM(status<>'ok') AS failed,
        CASE WHEN COUNT(cost)=COUNT(*) THEN SUM(cost) END AS cost
 FROM llm_usage_logs GROUP BY case_id, strategy
)
SELECT r.strategy, COUNT(*) AS cases, SUM(COALESCE(t.calls,0)) AS tool_calls,
       SUM(COALESCE(t.unavailable,0)) AS unavailable, SUM(COALESCE(u.requests,0)) AS requests,
       SUM(COALESCE(u.failed,0)) AS failed,
       CASE WHEN COUNT(u.requests)=COUNT(u.cost) THEN COALESCE(SUM(u.cost),0) END AS model_cost
FROM agent_results r LEFT JOIN tools t USING(case_id,strategy)
LEFT JOIN usage u USING(case_id,strategy) GROUP BY r.strategy;
