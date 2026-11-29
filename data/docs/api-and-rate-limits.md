# API and Rate Limits

## REST API

The Brightline REST API v2 is available at `https://api.brightline.example/v2`.
Authenticate with a personal access token in the `Authorization: Bearer <token>`
header. Tokens are created under **Profile → Developer → Tokens** and inherit the
permissions of the user who created them. API v1 is deprecated; see the release notes
for the shutdown date.

## Rate limits

Limits are applied per workspace, per minute:

| Plan       | Requests per minute |
|------------|---------------------|
| Free       | 60                  |
| Team       | 300                 |
| Business   | 1,000               |
| Enterprise | 3,000               |

When you exceed the limit the API returns **HTTP 429 Too Many Requests** with a
`Retry-After` header that tells you how many seconds to wait. To get a higher limit,
upgrade your plan or, on Enterprise, ask your account manager for a custom limit.

## Pagination

List endpoints use cursor pagination. Pass `limit` (maximum 100, default 25) and the
`next_cursor` value from the previous response.

## Webhooks

Webhooks send an HTTP POST to your endpoint when tasks are created, updated or
completed. Each request is signed with an HMAC-SHA256 signature in the
`X-Brightline-Signature` header. If your endpoint does not return a 2xx response, the
delivery is retried **5 times** with exponential backoff over 24 hours. After the final
failure the webhook is disabled and the Admins are notified by email.
