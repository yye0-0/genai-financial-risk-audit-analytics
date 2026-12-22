SELECT arm, COUNT(*) AS assigned, COUNT(submitted) AS n, AVG(seconds) AS mean_seconds,
       3600.0 / NULLIF(AVG(seconds), 0) AS cases_per_hour,
       AVG(correct) AS accuracy, SUM(unsafe) AS unsafe_clear, COUNT(unsafe) AS priority_n,
       AVG(unsafe) AS unsafe_rate, AVG(overridden) AS override_rate, AVG(edited) AS edit_rate,
       AVG(1-overridden) AS adoption_rate,
       AVG(CASE WHEN assisted=1 THEN viewed END) AS assistance_view_rate
FROM review_facts GROUP BY arm;
