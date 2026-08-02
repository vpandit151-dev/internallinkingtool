# SEO Internal Linking & Audit Suite

A complete, AI-powered website auditing tool that runs entirely in your browser. No coding required.

## Features

### 1. Broken Link Detection
- Checks every single link on your website
- Finds 404 errors, server errors (500), timeouts, and unreachable URLs
- Shows you the exact page and anchor text where the broken link lives

### 2. Smart Link Suggestions
- Uses AI (Sentence Transformers) to understand your page content
- Finds semantically related pages that should be linked together
- Suggests 3 natural anchor text options per link
- Shows the exact paragraph where you should place the link
- Gives each suggestion a priority score

### 3. Orphan Page Finder
- Detects pages with zero internal links pointing to them
- Suggests the best 3 parent pages to link from

### 4. Link Dilution Alert
- Flags pages with 80+ outgoing links
- Diluted link equity = weaker SEO signals

### 5. Over-Optimized Anchor Text Detection
- Finds exact-match keyword anchors used 3+ times
- Warns about Penguin penalty risk
- Suggests natural alternatives

### 6. Meta Audit
- Missing meta descriptions
- Duplicate title tags across pages
- Missing H1 tags
- Canonical tag mismatches
- Noindex pages wasting internal links

### 7. Topic Clustering (Silo Mapping)
- Automatically groups related pages into topic clusters using AI
- Identifies the best "pillar page" for each cluster
- Gives you a complete interlinking strategy per cluster

### 8. Page Authority & Depth Metrics
- Incoming link count per page
- Outgoing link count per page
- Click depth from homepage
- Response time per page
- Anchor text distribution analysis

### 9. Export Suite
- Link Suggestions CSV
- SEO Issues CSV
- Broken Links CSV
- Page Metrics CSV
- Anchor Text Distribution CSV
- Combined Excel workbook with all sheets

---

## How to Deploy (No Coding Needed)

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

---

## Free Tier Limits

| Limit | Details |
|-------|---------|
| Max pages per crawl | ~100 (limited by free server memory) |
| App sleep | Sleeps after 7 days of no visits (wake by visiting URL) |
| First build | Takes 5-8 minutes (downloads 150MB AI model) |
| Data storage | None — everything is temporary per session |

---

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

---

## Pro Tips

1. **Always fix broken links first** — they waste crawl budget
2. **Fix orphan pages second** — invisible pages = wasted content
3. **Sort suggestions by Priority Score** — tackle highest scores first
4. **Use Topic Clusters** to plan your next 3 months of content
5. **Download the Excel report** after every audit for your records

---

## Tech Stack (All Free & Open Source)

- **Streamlit** — Web interface
- **Sentence-Transformers** — AI content understanding
- **scikit-learn** — Topic clustering
- **BeautifulSoup** — HTML parsing
- **httpx** — Fast HTTP crawling
- **pandas** — Data processing

---

**Version:** 2.0 | **License:** MIT | **No data collection — 100% private**
