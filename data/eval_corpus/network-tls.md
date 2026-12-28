# DNS failures versus TLS handshake failures

A DNS resolution failure occurs before a TCP connection can be established to the intended hostname because the resolver cannot obtain a usable address. A TLS handshake failure occurs after name resolution and TCP connection, when the peers cannot negotiate or validate a secure session. Check resolver output and DNS error logs first; for TLS, inspect certificate validity, hostname matching, trust chain, protocol versions, and handshake logs.
