# Integrations

Integrations are installed by Admins from **Settings → Integrations** unless noted.

## Slack

The Slack integration posts task notifications to a channel you choose for each
project, and adds the `/brightline` command for creating tasks from Slack. Each user
must also connect their own Slack account under **Profile → Notifications** to receive
personal direct-message notifications.

## GitHub

Connect a GitHub organisation to link code to tasks. Include the task key, for example
`BL-123`, in a branch name, commit message or pull request title and the pull request
appears on the task automatically. When a linked pull request is merged, the task moves
to *Done* if the project has the "Close tasks on merge" option enabled.

## Google Calendar

Tasks with due dates can be shown in Google Calendar. The sync is **one-way**: changes
made in Brightline appear in the calendar, but editing the event in Google Calendar
does not change the task. Each user connects their own calendar.

## Zapier

Brightline's Zapier app supports triggers for new and completed tasks and actions for
creating tasks and comments. It is available on Team plans and above.

## Removing an integration

Removing an integration stops all syncing immediately. Data that was already synced,
such as linked pull requests, stays on the tasks.
