# Internal Linking Engine

## What this is
A free, AI-powered tool that crawls your website and suggests contextual internal links with anchor text. It also finds problems like orphan pages and irrelevant links.

## How to deploy (No coding needed)

### Step 1: Create a GitHub account
1. Go to https://github.com/signup
2. Enter your email, create a password, choose a username
3. Click "Create account" and verify your email

### Step 2: Create a new repository
1. Log into GitHub
2. Click the green "New" button (or go to https://github.com/new)
3. Repository name: `internal-link-tool`
4. Make sure "Public" is selected
5. Click "Create repository"

### Step 3: Upload the files
1. Inside your new repository, click "uploading an existing file"
2. Drag and drop ALL 3 files from this folder:
   - `app.py`
   - `requirements.txt`
   - `README.md`
3. Click "Commit changes"

### Step 4: Deploy on Streamlit Cloud
1. Go to https://streamlit.io/cloud
2. Click "Sign in with GitHub" and authorize it
3. Click "New app"
4. Select your `internal-link-tool` repository
5. Main file path: `app.py`
6. Click "Deploy"
7. Wait 3-5 minutes for the first build (it downloads the AI model)

### Step 5: Use your tool
1. Streamlit will give you a URL like: `https://internal-link-tool-abc123.streamlit.app`
2. Open that URL in any browser
3. Enter any website URL and click "Analyze"
4. Wait 2-5 minutes for results
5. Download CSV reports

## Important Notes
- **First deployment takes 5-8 minutes** because it downloads a 150MB AI model
- **Free tier limits:** The tool can crawl up to ~100 pages per analysis. For larger sites, the free server may run out of memory.
- **The tool does not store data** — each analysis is temporary and disappears when you close the page.
- **If the app sleeps:** Streamlit Cloud free apps go to sleep after 7 days of inactivity. Just visit the URL to wake it up (takes 30 seconds).

## Troubleshooting

**"Error: Could not crawl enough pages"**
- Make sure you typed the full URL with https://
- Try adding or removing www. (some sites redirect)
- Check if the site blocks crawlers

**App shows "Loading AI model" for a long time**
- This is normal on first run. The model is ~150MB.
- If it takes more than 10 minutes, refresh the page.

**Analysis stops halfway**
- The free server has limited memory. Reduce "Max pages" to 30 and try again.
- Some websites have very large pages that use too much memory.

## Support
If you get stuck, check the Streamlit Cloud status at https://status.streamlit.io
