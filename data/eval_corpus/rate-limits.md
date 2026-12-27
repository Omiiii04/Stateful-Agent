# HTTP 429 rate limiting

HTTP 429 Too Many Requests indicates that the client exceeded a rate limit. When a Retry-After header is present, treat it as the server's requested minimum delay. Otherwise use bounded exponential backoff with jitter, reduce concurrency, and respect the provider's documented quota. Avoid immediate retry loops.
