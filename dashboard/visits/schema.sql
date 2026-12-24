-- One row per browser, tab and day (Eastern time). A "visit day" is a distinct (day, visitor).
CREATE TABLE IF NOT EXISTS visits (
    day     TEXT NOT NULL,                  -- YYYY-MM-DD, Eastern time
    visitor TEXT NOT NULL,                  -- random id saved in the browser; a phone and a laptop are two
    tab     TEXT NOT NULL,                  -- the tab's ?view= name: start, breakouts, ...
    version TEXT NOT NULL DEFAULT 'none',   -- the A/B test version shown that day; 'none' outside a test
    PRIMARY KEY (day, visitor, tab)
);
