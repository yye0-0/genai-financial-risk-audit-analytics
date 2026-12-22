SELECT risk, override_reason, COUNT(*) AS overrides, AVG(correct) AS accuracy
FROM review_facts WHERE overridden=1 GROUP BY risk, override_reason ORDER BY overrides DESC;
