SELECT date(opened,'unixepoch') AS day_utc, arm, COUNT(opened) AS exposures,
       COUNT(submitted) AS submissions, AVG(seconds) AS seconds, AVG(correct) AS accuracy
FROM review_facts WHERE opened IS NOT NULL GROUP BY day_utc, arm ORDER BY day_utc, arm;
