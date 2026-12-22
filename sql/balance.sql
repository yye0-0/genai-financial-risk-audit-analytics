SELECT reviewer, arm, COUNT(*) AS assigned, COUNT(opened) AS opened,
       COUNT(submitted) AS completed, SUM(high_risk) AS priority_cases
FROM review_facts GROUP BY reviewer, arm ORDER BY reviewer, arm;
