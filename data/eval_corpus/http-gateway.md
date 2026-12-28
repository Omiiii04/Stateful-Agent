# HTTP gateway failures: 502 and 504

HTTP 502 Bad Gateway indicates that a gateway or proxy received an invalid response from an upstream server. HTTP 504 Gateway Timeout indicates that the gateway did not receive a timely upstream response. Correlate request IDs with gateway and upstream logs, compare upstream connect and response timings, and inspect health, DNS, and TLS. Do not assume a 502 and a 504 have the same root cause.
