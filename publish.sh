#!/usr/bin/env bash
# snapshot logs and audio to the results branch
exec 9>/tmp/pub.lock; flock 9
echo "$1 $(date -u +%T)" > /tmp/out/status.txt
{ free -m; uptime; ps aux --sort=-rss | head -4 | cut -c1-140; } > /tmp/out/mem.txt
tail -c 30000 /tmp/ace.log > /tmp/out/ace.log 2>/dev/null
rm -rf /tmp/pub; cp -r /tmp/out /tmp/pub; cd /tmp/pub; git init -q -b "$RESULTS"; git add -A
git -c user.name=ci -c user.email=ci@users.noreply.github.com commit -qm results
git push -qf "https://x-access-token:$TOKEN@github.com/$GITHUB_REPOSITORY" "$RESULTS" || true
