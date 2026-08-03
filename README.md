# SEO Internal Linking & Audit Suite v3.0 (Modular)

A complete, AI-powered website auditing tool. **Now modular** — run only the tools you need.

## What's New in v3.0

### Modular Tool Selection
Instead of running all features at once, you can now pick exactly what you need:

- **Broken Links Only** (~1-3 min) — Just scan for 404s and broken URLs
- **Link Opportunities Only** (~3-5 min) — Just get AI link suggestions with anchor text
- **SEO Health Check** (~2-4 min) — Broken links + SEO audit + metrics
- **Full Audit** (~5-8 min) — All modules together
- **Custom** — Pick any combination of the 5 modules

This saves time and server resources.

## Features

### 1. Broken Link Checker
- Checks every single link on your website
- Finds 404 errors, server errors (500), timeouts, and unreachable URLs
- Shows exact source page and anchor text

### 2. Smart Link Suggestions
- AI understands your page content
- Finds semantically related pages to link
- Suggests 3 natural anchor text options per link
- Shows exact paragraph where to place the link

### 3. SEO Issue Audit
- Orphan pages (zero incoming links)
- Link dilution (80+ outgoing links)
- Over-optimized anchor text
- Missing meta descriptions
- Duplicate title tags
- Missing H1 tags
- Canonical mismatches
- Slow pages
- Irrelevant internal links

### 4. Topic Cluster Mapper
- AI groups pages into semantic clusters
- Identifies best pillar page per cluster
- Gives interlinking strategy per cluster

### 5. Page Metrics & Authority
- Incoming/outgoing link counts
- Click depth from homepage
- Response times
- Anchor text distribution chart

## How to Deploy

### Step 1: Create GitHub Account
1. Go to https://github.com/signup
2. Enter email, password, username
3. Verify your email

### Step 2: Create Repository
1. Go to https://github.com/new
2. Repository name: `seo-link-audit-suite`
3. Select **Public**
4. Click **Create repository**
5. Click **"uploading an existing file"**
6. Drag and drop ALL 3 files from this folder
7. Click **Commit changes**

### Step 3: Deploy on Streamlit Cloud
1. Go to https://streamlit.io/cloud
2. Click **Sign in with GitHub**
3. Click **New app**
4. Repository: select `seo-link-audit-suite`
5. Main file path: `app.py`
6. Click **Deploy**
7. Wait 5-8 minutes for first build
8. Your live URL appears — bookmark it!

## Free Tier Limits

| Limit | Details |
|-------|---------|
| Max pages per crawl | ~100 (limited by free server memory) |
| App sleep | Sleeps after 7 days of no visits (wake by visiting URL) |
| First build | Takes 5-8 minutes (downloads 150MB AI model) |
| Data storage | None — everything is temporary per session |

## Troubleshooting

**"Could not crawl enough pages"**
- Make sure URL starts with `https://`
- Try with and without `www.`
- Check if robots.txt blocks crawlers

**App crashes during analysis**
- Reduce "Max pages" to 30
- Some sites have very large pages that exhaust memory

**"Loading AI model" takes forever**
- Normal on first deploy. The model is ~150MB.
- If stuck 10+ minutes, reboot from Streamlit dashboard

## Pro Tips

1. **Start with "Broken Links Only"** for a quick 2-minute health check
2. **Use "Link Opportunities Only"** when planning content updates
3. **Run "Full Audit"** once a month for comprehensive reporting
4. **Download CSVs after every run** — data is not saved between sessions

## Tech Stack

- **Streamlit** — Web interface
- **Sentence-Transformers** — AI content understanding
- **scikit-learn** — Topic clustering
- **BeautifulSoup** — HTML parsing
- **httpx** — Fast HTTP crawling
- **pandas** — Data processing

**Version:** 3.0 Modular | **License:** MIT | **100% private — no data stored**
