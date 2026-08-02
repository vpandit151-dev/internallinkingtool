import streamlit as st
import httpx
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re
from dataclasses import dataclass
from typing import List, Set
import pandas as pd

# ========== PAGE SETUP ==========
st.set_page_config(page_title="Internal Linking Engine", layout="wide", page_icon="🔗")

# Custom CSS for better look
st.markdown("""
<style>
    .stProgress > div > div > div > div {
        background-color: #2563eb;
    }
    .metric-card {
        background: #f8fafc;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
    }
    .suggestion-box {
        background: #ffffff;
        border-left: 4px solid #2563eb;
        padding: 16px;
        margin: 12px 0;
        border-radius: 0 8px 8px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .issue-high {
        border-left-color: #ef4444 !important;
        background: #fef2f2 !important;
    }
    .issue-medium {
        border-left-color: #f59e0b !important;
        background: #fffbeb !important;
    }
    .issue-low {
        border-left-color: #3b82f6 !important;
        background: #eff6ff !important;
    }
</style>
""", unsafe_allow_html=True)

# ========== DATA MODELS ==========
@dataclass
class Page:
    url: str
    title: str
    h1: str
    body_text: str
    outgoing_links: List[str]
    word_count: int

# ========== CRAWLER ==========
class SiteCrawler:
    def __init__(self, base_url: str, max_pages: int = 100):
        self.base_url = base_url.rstrip('/')
        self.domain = urlparse(base_url).netloc
        self.visited: Set[str] = set()
        self.pages: List[Page] = []
        self.max_pages = max_pages

    def is_internal(self, url: str) -> bool:
        parsed = urlparse(url)
        return parsed.netloc == self.domain or parsed.netloc == ''

    def normalize(self, url: str) -> str:
        return url.split('#')[0].rstrip('/')

    def crawl(self):
        to_visit = [self.normalize(self.base_url)]
        progress_bar = st.progress(0, text="Starting crawl...")

        with httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as client:
            while to_visit and len(self.visited) < self.max_pages:
                url = to_visit.pop(0)
                norm_url = self.normalize(url)
                if norm_url in self.visited:
                    continue

                try:
                    resp = client.get(norm_url)
                    if resp.status_code != 200:
                        continue
                    if 'text/html' not in resp.headers.get('content-type', ''):
                        continue

                    soup = BeautifulSoup(resp.text, 'html.parser')
                    title = soup.title.string if soup.title else ''
                    h1_tag = soup.find('h1')
                    h1 = h1_tag.get_text(strip=True) if h1_tag else ''

                    # Clean body - remove nav/footer/scripts
                    for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
                        tag.decompose()

                    body = soup.find('main') or soup.find('article') or soup.find('body')
                    body_text = body.get_text(separator=' ', strip=True) if body else ''

                    # Extract links
                    links = []
                    for a in soup.find_all('a', href=True):
                        full = urljoin(norm_url, a['href'])
                        full_norm = self.normalize(full)
                        if self.is_internal(full_norm) and full_norm != norm_url:
                            links.append(full_norm)
                            if full_norm not in self.visited and full_norm not in to_visit:
                                to_visit.append(full_norm)

                    self.pages.append(Page(
                        url=norm_url,
                        title=title,
                        h1=h1,
                        body_text=body_text,
                        outgoing_links=list(set(links)),
                        word_count=len(body_text.split())
                    ))
                    self.visited.add(norm_url)

                    progress = min(len(self.visited) / self.max_pages, 1.0)
                    progress_bar.progress(progress, text=f"Crawled {len(self.visited)} pages... Found: {norm_url[:60]}...")

                except Exception:
                    continue

        progress_bar.empty()
        return self.pages

# ========== NLP ENGINE ==========
class NLPEngine:
    def __init__(self):
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')

    def embed_pages(self, pages: List[Page]):
        texts = []
        for p in pages:
            snippet = p.body_text[:600]
            texts.append(f"{p.title}. {p.h1}. {snippet}")
        return self.encoder.encode(texts, show_progress_bar=False)

    def extract_anchor_candidates(self, source: Page, target_title: str, top_n: int = 3):
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', source.body_text)
        sentences = [s.strip() for s in sentences if 20 < len(s.strip()) < 300]
        if not sentences:
            return []

        # Embed sentences and target
        sent_embs = self.encoder.encode(sentences)
        target_emb = self.encoder.encode([target_title])

        sims = cosine_similarity(sent_embs, target_emb).flatten()
        top_indices = sims.argsort()[-top_n:][::-1]

        candidates = []
        for idx in top_indices:
            sent = sentences[idx]
            words = sent.split()
            if len(words) >= 4:
                # Find best 4-word window
                best_phrase = " ".join(words[:4])
                best_sim = 0
                for i in range(len(words) - 3):
                    phrase = " ".join(words[i:i+4])
                    p_emb = self.encoder.encode([phrase])
                    sim = cosine_similarity(p_emb, target_emb)[0][0]
                    if sim > best_sim:
                        best_sim = sim
                        best_phrase = phrase
                candidates.append(best_phrase)
            else:
                candidates.append(sent)

        return list(dict.fromkeys(candidates))

# ========== SUGGESTER ==========
class LinkSuggester:
    def __init__(self, nlp: NLPEngine):
        self.nlp = nlp

    def generate(self, pages: List[Page], embeddings: np.ndarray, max_per_page: int = 5):
        sim_matrix = cosine_similarity(embeddings)
        suggestions = []

        for i in range(len(pages)):
            for j in range(len(pages)):
                if i == j:
                    continue
                score = sim_matrix[i][j]
                if score >= 0.40:
                    source = pages[i]
                    target = pages[j]

                    if target.url in source.outgoing_links:
                        continue

                    anchors = self.nlp.extract_anchor_candidates(source, target.title, top_n=3)
                    if anchors:
                        suggestions.append({
                            'source_url': source.url,
                            'source_title': source.title,
                            'target_url': target.url,
                            'target_title': target.title,
                            'similarity': float(score),
                            'anchors': anchors,
                            'context': self._get_context(source.body_text, anchors[0])
                        })

        suggestions.sort(key=lambda x: x['similarity'], reverse=True)

        source_counts = {}
        filtered = []
        for s in suggestions:
            src = s['source_url']
            if source_counts.get(src, 0) < max_per_page:
                filtered.append(s)
                source_counts[src] = source_counts.get(src, 0) + 1

        return filtered

    def _get_context(self, body: str, anchor: str, window: int = 120):
        idx = body.lower().find(anchor.lower())
        if idx == -1:
            return ""
        start = max(0, idx - window)
        end = min(len(body), idx + len(anchor) + window)
        return "..." + body[start:end] + "..."

# ========== AUDITOR ==========
class LinkAuditor:
    def __init__(self, nlp: NLPEngine):
        self.nlp = nlp

    def audit(self, pages: List[Page], embeddings: np.ndarray):
        issues = []
        url_map = {p.url: p for p in pages}

        # Orphan pages
        all_incoming = set()
        for p in pages:
            for link in p.outgoing_links:
                all_incoming.add(link)

        for p in pages:
            if p.url not in all_incoming and p.url != pages[0].url:
                idx = pages.index(p)
                sims = []
                for i, other in enumerate(pages):
                    if i != idx:
                        sim = cosine_similarity([embeddings[idx]], [embeddings[i]])[0][0]
                        sims.append((other.url, other.title, float(sim)))
                sims.sort(key=lambda x: x[2], reverse=True)
                top_parents = sims[:3]

                issues.append({
                    'type': 'Orphan Page',
                    'severity': 'High',
                    'url': p.url,
                    'description': "No internal pages link to this page. Search engines may struggle to find it.",
                    'fix': f"Add links from these related pages: {', '.join([x[1] for x in top_parents])}"
                })

        # Irrelevant links
        for p in pages:
            for link in p.outgoing_links:
                if link in url_map:
                    target = url_map[link]
                    idx_s = pages.index(p)
                    idx_t = pages.index(target)
                    sim = cosine_similarity([embeddings[idx_s]], [embeddings[idx_t]])[0][0]
                    if sim < 0.25:
                        issues.append({
                            'type': 'Irrelevant Link',
                            'severity': 'Medium',
                            'url': p.url,
                            'target': link,
                            'description': f"Links to unrelated page '{target.title}' (relevance: {sim:.0%})",
                            'fix': "Remove this link or replace it with a more relevant internal page."
                        })

        # Link dilution
        for p in pages:
            if len(p.outgoing_links) > 80:
                issues.append({
                    'type': 'Link Dilution',
                    'severity': 'Low',
                    'url': p.url,
                    'description': f"Page has {len(p.outgoing_links)} outgoing links, diluting link value.",
                    'fix': "Reduce to under 50 high-quality internal links."
                })

        return issues

# ========== STREAMLIT UI ==========
st.title("🔗 Internal Linking Engine")
st.markdown("""
This tool crawls your website, understands your content using AI, and suggests contextual internal links 
with natural anchor text. It also finds problems like orphan pages and irrelevant links.

**How to use:** Enter your website URL below → Click Analyze → Wait 2-5 minutes → Get your report.
""")

# Session state
if 'results' not in st.session_state:
    st.session_state.results = None
if 'analyzing' not in st.session_state:
    st.session_state.analyzing = False

# Input section
with st.container(border=True):
    st.subheader("Start New Analysis")
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        site_url = st.text_input("Enter your website URL", placeholder="https://www.yoursite.com", label_visibility="collapsed")
    with col2:
        max_pages = st.number_input("Max pages to crawl", min_value=10, max_value=200, value=50)
    with col3:
        analyze_btn = st.button("🚀 Analyze", type="primary", use_container_width=True, disabled=st.session_state.analyzing)

if analyze_btn:
    if not site_url.startswith(('http://', 'https://')):
        st.error("⚠️ Please enter a full URL starting with https:// (for example: https://www.example.com)")
    else:
        st.session_state.analyzing = True
        st.session_state.results = None
        st.rerun()

# Analysis execution
if st.session_state.analyzing and st.session_state.results is None:
    try:
        with st.status("Running analysis... Please do not close this page.", expanded=True) as status:
            # Step 1: Crawl
            st.write("🕷️ Step 1/4: Crawling your website...")
            crawler = SiteCrawler(site_url, int(max_pages))
            pages = crawler.crawl()
            st.write(f"✅ Crawled {len(pages)} pages successfully")

            if len(pages) < 2:
                st.error("❌ Could not crawl enough pages. Please check your URL and make sure your site allows crawlers.")
                st.session_state.analyzing = False
                st.stop()

            # Step 2: NLP
            st.write("🧠 Step 2/4: Understanding page topics with AI...")
            nlp = NLPEngine()
            embeddings = nlp.embed_pages(pages)
            st.write("✅ AI model analyzed all pages")

            # Step 3: Suggestions
            st.write("🔗 Step 3/4: Finding link opportunities...")
            suggester = LinkSuggester(nlp)
            suggestions = suggester.generate(pages, embeddings)
            st.write(f"✅ Found {len(suggestions)} contextual link suggestions")

            # Step 4: Audit
            st.write("🔍 Step 4/4: Checking for interlinking issues...")
            auditor = LinkAuditor(nlp)
            issues = auditor.audit(pages, embeddings)
            st.write(f"✅ Audit complete — {len(issues)} issues found")

        # Store results
        st.session_state.results = {
            'pages': pages,
            'suggestions': suggestions,
            'issues': issues,
            'total_pages': len(pages)
        }
        st.session_state.analyzing = False
        st.rerun()

    except Exception as e:
        st.error(f"❌ Something went wrong: {str(e)}")
        st.session_state.analyzing = False

# Results Dashboard
if st.session_state.results:
    res = st.session_state.results

    st.divider()
    st.subheader("📊 Analysis Results")

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Pages Crawled", res['total_pages'])
    with c2:
        st.metric("Link Opportunities", len(res['suggestions']))
    with c3:
        st.metric("Issues Found", len(res['issues']))
    with c4:
        high_count = len([i for i in res['issues'] if i['severity'] == 'High'])
        st.metric("High Priority Issues", high_count, delta="Fix these first!" if high_count > 0 else None, delta_color="inverse")

    st.divider()

    tab1, tab2, tab3 = st.tabs(["📋 Link Suggestions", "⚠️ Issues to Fix", "📥 Export Report"])

    # TAB 1: SUGGESTIONS
    with tab1:
        if not res['suggestions']:
            st.info("🎉 No new link suggestions found. Your internal linking is already very comprehensive!")
        else:
            st.markdown(f"**Found {len(res['suggestions'])} contextual link opportunities**")
            st.caption("Each card shows a source page, a target page, and 3 suggested anchor texts. Click 'Show Context' to see exactly where to place the link.")

            # Filter
            sources = ["All Pages"] + sorted(list(set([s['source_url'] for s in res['suggestions']])))
            selected = st.selectbox("Filter by source page", sources)

            count = 0
            for sug in res['suggestions']:
                if selected != "All Pages" and sug['source_url'] != selected:
                    continue
                count += 1

                with st.container(border=True):
                    cols = st.columns([3, 2])
                    with cols[0]:
                        st.markdown(f"**🔗 From:** [{sug['source_title'] or sug['source_url']}]({sug['source_url']})")
                        st.markdown(f"**➡️ To:** [{sug['target_title'] or sug['target_url']}]({sug['target_url']})")
                        st.caption(f"Relevance Match: {sug['similarity']:.0%}")
                    with cols[1]:
                        st.markdown("**Suggested Anchor Text:**")
                        for anchor in sug['anchors']:
                            st.code(anchor, language=None)

                    with st.expander("📍 Show Context & Instructions"):
                        st.markdown(f"**Where to add the link:**")
                        st.markdown(f"*...{sug['context']}...*")
                        st.markdown("---")
                        st.markdown("""
                        **Action Steps:**
                        1. Open the source page in your CMS (WordPress, Shopify, etc.)
                        2. Find the text section shown above
                        3. Select one of the suggested anchor texts
                        4. Add a hyperlink to the target page
                        5. Save and publish
                        """)

            if selected != "All Pages" and count == 0:
                st.info("No suggestions for this specific page.")

    # TAB 2: ISSUES
    with tab2:
        if not res['issues']:
            st.success("✅ No issues found! Your site structure looks healthy.")
        else:
            st.markdown(f"**{len(res['issues'])} issues need attention**")

            # Severity filter
            sev_filter = st.multiselect("Filter by priority", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])

            for issue in res['issues']:
                if issue['severity'] not in sev_filter:
                    continue

                css_class = f"issue-{issue['severity'].lower()}"
                icon = "🔴" if issue['severity'] == 'High' else "🟠" if issue['severity'] == 'Medium' else "🔵"

                with st.container(border=True):
                    st.markdown(f'<div class="suggestion-box {css_class}">', unsafe_allow_html=True)
                    st.markdown(f"{icon} **{issue['type']}** — {issue['severity']} Priority")
                    st.markdown(f"**Page:** `{issue['url']}`")
                    if issue.get('target'):
                        st.markdown(f"**Linked to:** `{issue['target']}`")
                    st.markdown(f"**Problem:** {issue['description']}")
                    st.info(f"💡 **How to fix:** {issue['fix']}")
                    st.markdown('</div>', unsafe_allow_html=True)

    # TAB 3: EXPORT
    with tab3:
        st.subheader("Download Your Report")

        col1, col2 = st.columns(2)

        with col1:
            if res['suggestions']:
                df_sug = pd.DataFrame(res['suggestions'])
                csv_sug = df_sug.to_csv(index=False)
                st.download_button(
                    label="📥 Download Link Suggestions (CSV)",
                    data=csv_sug,
                    file_name='link_suggestions.csv',
                    mime='text/csv',
                    use_container_width=True
                )
            else:
                st.button("📥 Download Link Suggestions (CSV)", disabled=True, use_container_width=True)

        with col2:
            if res['issues']:
                df_iss = pd.DataFrame(res['issues'])
                csv_iss = df_iss.to_csv(index=False)
                st.download_button(
                    label="📥 Download Issues Report (CSV)",
                    data=csv_iss,
                    file_name='link_issues.csv',
                    mime='text/csv',
                    use_container_width=True
                )
            else:
                st.button("📥 Download Issues Report (CSV)", disabled=True, use_container_width=True)

        st.divider()
        st.markdown("""
        **How to use these CSV files:**

        1. **Download both files** using the buttons above
        2. **Open in Google Sheets** or Microsoft Excel
        3. **Start with the Issues file** — fix all High priority items first
        4. **Give the Suggestions file** to your content team or VA
        5. **Track progress** by marking rows as 'Done' in the spreadsheet

        **Pro tip:** Sort the suggestions by `similarity` column (highest first) to tackle the most valuable links first.
        """)

    st.divider()
    if st.button("🔄 Run New Analysis", type="secondary"):
        st.session_state.results = None
        st.session_state.analyzing = False
        st.rerun()

# Footer
st.divider()
st.caption("Built with AI. No data is stored — everything runs in your browser session.")
