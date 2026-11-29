# Troubleshooting

Check **status.brightline.example** first to see whether there is a known incident.

## Notifications are not arriving

1. Check **Profile → Notifications** and make sure the channel (email, Slack, desktop)
   is enabled for the event type.
2. For Slack direct messages, make sure you have connected your personal Slack account;
   the workspace-level Slack integration alone only posts to channels.
3. Check that the project is not muted in your sidebar.
4. For email, add notifications@brightline.example to your allow-list.

## Desktop app is not syncing

Changes made offline are queued and sync when the connection returns. If items stay
out of date for more than a few minutes, sign out and back in. As a last resort, use
**Help → Clear local cache**, which removes unsynced offline changes, so sync first if
you can.

## Common error codes

| Code        | Meaning                                                       |
|-------------|---------------------------------------------------------------|
| BL-E401     | Your session expired or your token is invalid. Sign in again. |
| BL-E403     | You do not have permission for this project or action.        |
| BL-E409     | Someone else edited the task at the same time; reload it.     |
| BL-E413     | Attachment too large. The limit is 250 MB per file.           |

## Contacting support

Free plan users can use the community forum. Paid plans can email
support@brightline.example; Business plans get a first response within 8 business
hours and Enterprise plans within 1 hour for urgent issues.
