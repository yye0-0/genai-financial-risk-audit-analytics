SELECT arm, COUNT(*) AS assigned, COUNT(opened) AS opened, SUM(evidence) AS checked_evidence,
       SUM(assisted) AS assistance_available, SUM(viewed) AS viewed_assistance,
       COUNT(submitted) AS completed, SUM(timed_out) AS late,
       ROUND(1.0 * COUNT(submitted) / COUNT(*), 4) AS completion_rate
FROM review_facts GROUP BY arm;
