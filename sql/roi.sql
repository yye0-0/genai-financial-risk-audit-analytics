-- Parameterised capacity scenario. Missing arm times propagate as NULL.
WITH times AS (
 SELECT AVG(CASE WHEN arm='A' THEN seconds END) AS a,
        AVG(CASE WHEN arm='B' THEN seconds END) AS b FROM review_facts
)
SELECT (a-b)*:volume/3600.0 AS hours,
       (a-b)*:volume/3600.0*:hourly AS capacity_value,
       (a-b)*:volume/3600.0*:hourly - :volume*(:unit_cost+:qa) - :fixed + :risk_delta AS scenario_net
FROM times;
