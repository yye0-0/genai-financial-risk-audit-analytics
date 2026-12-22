WITH groups AS (
 SELECT id, 'risk' AS dimension, risk AS segment FROM review_facts
 UNION ALL SELECT id, 'type', kind FROM review_facts
 UNION ALL SELECT id, 'complexity', complexity FROM review_facts
 UNION ALL SELECT id, 'amount', CASE WHEN amount>=200000 THEN '200k+' ELSE '<200k' END FROM review_facts
)
SELECT dimension, segment, arm, COUNT(*) AS assigned, COUNT(submitted) AS n,
       AVG(seconds) AS seconds, AVG(correct) AS accuracy, AVG(unsafe) AS unsafe_rate,
       AVG(overridden) AS override_rate
FROM groups JOIN review_facts USING(id) GROUP BY dimension, segment, arm ORDER BY dimension, segment, arm;
