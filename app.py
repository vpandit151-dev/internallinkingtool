import streamlit as st
import httpx
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, urldefrag
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import re
from dataclasses import dataclass, field
from typing import List, Set, Dict, Tuple, Optional
import pandas as pd
from collections import defaultdict, Counter
import time
import io

# ========== PAGE SETUP ==========
st.set_page_config(
    page_title="SEO Internal Linking & Audit Suite",
    layout="wide",
    page_icon="🔍",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1e293b; margin-bottom: 0.5rem; }
    .sub-header { color: #64748b; font-size: 1.05rem; margin-bottom: 2rem; }
    .metric-card { background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%); padding: 20px; border-radius: 12px; border: 1px solid #cbd5e1; text-align: center; }
    .metric-value { font-size: 2rem; font-weight: 700; color: #0f172a; }
    .metric-label { font-size: 0.85rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
    .card { background: #ffffff; border-left: 4px solid #2563eb; padding: 18px; margin: 10px 0; border-radius: 0 10px 10px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
    .card-broken { border-left-color: #dc2626 !important; background: #fef2f2 !important; }
    .card-orphan { border-left-color: #ea580c !important; background: #fff7ed !important; }
    .card-dilution { border-left-color: #ca8a04 !important; background: #fefce8 !important; }
    .card-anchor { border-left-color: #7c3aed !important; background: #f5f3ff !important; }
    .card-silo { border-left-color: #059669 !important; background: #ecfdf5 !important; }
    .severity-high { color: #dc2626; font-weight: 700; }
    .severity-medium { color: #ea580c; font-weight: 700; }
    .severity-low { color: #ca8a04; font-weight: 700; }
    .severity-info { color: #2563eb; font-weight: 700; }
    .anchor-pill { display: inline-block; background: #f1f5f9; border: 1px solid #cbd5e1; padding: 4px 10px; border-radius: 20px; font-size: 0.85rem; margin: 2px; font-family: monospace; }
    .context-box { background: #f8fafc; padding: 12px; border-radius: 8px; border: 1px dashed #cbd5e1; font-style: italic; color: #475569; margin-top: 8px; }
</style>
""", unsafe_allow_html=True)

# ========== DATA MODELS ==========
@dataclass
class Page:
    url: str
    title: str
    h1: str
    meta_desc: str
    body_text: str
    outgoing_links: List[str]
    outgoing_anchors: Dict[str, str] = field(default_factory=dict)
    word_count: int = 0
    status_code: int = 200
    response_time_ms: float = 0.0
    canonical: str = ""
    noindex: bool = False
    heading_structure: List[str] = field(default_factory=list)

@dataclass
class BrokenLink:
    source_url: str
    target_url: str
    anchor_text: str
    status_code: int
    error_type: str

@dataclass
class LinkSuggestion:
    source_url: str
    source_title: str
    target_url: str
    target_title: str
    similarity: float
    anchors: List[str]
    context: str
    placement_paragraph: str
    priority_score: float

@dataclass
class AuditIssue:
    issue_type: str
    severity: str
    url: str
    target_url: Optional[str] = None
    description: str = ""
    fix: str = ""
    metric_value: Optional[str] = None

# ========== CRAWLER ==========
class SiteCrawler:
    def __init__(self, base_url: str, max_pages: int = 100, check_broken: bool = True):
        self.base_url = base_url.rstrip('/')
        parsed = urlparse(self.base_url)
        self.domain = parsed.netloc
        self.scheme = parsed.scheme
        self.visited: Set[str] = set()
        self.pages: List[Page] = []
        self.broken_links: List[BrokenLink] = []
        self.max_pages = max_pages
        self.check_broken = check_broken
        self.all_discovered_urls: Set[str] = set()
        self.url_to_status: Dict[str, Tuple[int, str]] = {}
    
    def normalize(self, url: str) -> str:
        url = url.strip()
        if not url:
            return ""
        url, _ = urldefrag(url)
        url = url.rstrip('/')
        if url.endswith('/index.html'):
            url = url[:-11]
        return url
    
    def is_internal(self, url: str) -> bool:
        parsed = urlparse(url)
        if not parsed.netloc:
            return True
        return parsed.netloc == self.domain
    
    def resolve_url(self, base: str, href: str) -> str:
        full = urljoin(base, href)
        parsed = urlparse(full)
        if not parsed.scheme:
            full = f"{self.scheme}:{full}" if full.startswith('//') else f"{self.scheme}://{self.domain}{full}"
        return self.normalize(full)
    
    def crawl(self, progress_callback=None):
        start_url = self.normalize(self.base_url)
        to_visit = [start_url]
        self.all_discovered_urls.add(start_url)
        
        with httpx.Client(timeout=25, follow_redirects=True, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }) as client:
            while to_visit and len(self.visited) < self.max_pages:
                url = to_visit.pop(0)
                norm = self.normalize(url)
                if not norm or norm in self.visited:
                    continue
                
                try:
                    t0 = time.time()
                    resp = client.get(norm)
                    rt = (time.time() - t0) * 1000
                    
                    self.url_to_status[norm] = (resp.status_code, "OK")
                    
                    if resp.status_code != 200:
                        continue
                    
                    content_type = resp.headers.get('content-type', '')
                    if 'text/html' not in content_type:
                        continue
                    
                    soup = BeautifulSoup(resp.text, 'html.parser')
                    
                    title = soup.title.string.strip() if soup.title and soup.title.string else ""
                    
                    meta_desc = ""
                    meta_tag = soup.find('meta', attrs={'name': 'description'})
                    if meta_tag:
                        meta_desc = meta_tag.get('content', '')
                    
                    canonical = ""
                    canon_tag = soup.find('link', attrs={'rel': 'canonical'})
                    if canon_tag:
                        canonical = canon_tag.get('href', '')
                    
                    robots = soup.find('meta', attrs={'name': 'robots'})
                    noindex = False
                    if robots:
                        noindex = 'noindex' in (robots.get('content', '') or '').lower()
                    
                    h1_tag = soup.find('h1')
                    h1 = h1_tag.get_text(strip=True) if h1_tag else ""
                    
                    headings = []
                    for h in soup.find_all(['h1','h2','h3','h4']):
                        txt = h.get_text(strip=True)
                        if txt:
                            headings.append(f"{h.name.upper()}: {txt[:80]}")
                    
                    for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'noscript', 'iframe']):
                        tag.decompose()
                    
                    body = soup.find('main') or soup.find('article') or soup.find('body')
                    body_text = body.get_text(separator=' ', strip=True) if body else ""
                    
                    links = []
                    anchors = {}
                    for a in soup.find_all('a', href=True):
                        href = a['href'].strip()
                        if href.startswith(('mailto:', 'tel:', 'javascript:', '#')):
                            continue
                        full = self.resolve_url(norm, href)
                        if not full:
                            continue
                        
                        anchor_txt = a.get_text(strip=True) or "[image/no-text]"
                        
                        if self.is_internal(full):
                            nfull = self.normalize(full)
                            if nfull and nfull != norm:
                                links.append(nfull)
                                anchors[nfull] = anchor_txt
                                if nfull not in self.visited and nfull not in to_visit:
                                    to_visit.append(nfull)
                                    self.all_discovered_urls.add(nfull)
                    
                    self.pages.append(Page(
                        url=norm,
                        title=title,
                        h1=h1,
                        meta_desc=meta_desc,
                        body_text=body_text,
                        outgoing_links=list(dict.fromkeys(links)),
                        outgoing_anchors=anchors,
                        word_count=len(body_text.split()),
                        status_code=resp.status_code,
                        response_time_ms=round(rt, 1),
                        canonical=canonical,
                        noindex=noindex,
                        heading_structure=headings[:15]
                    ))
                    self.visited.add(norm)
                    
                    if progress_callback:
                        progress_callback(len(self.visited), self.max_pages, norm)
                        
                except httpx.TimeoutException:
                    self.url_to_status[norm] = (0, "Timeout")
                except Exception:
                    self.url_to_status[norm] = (0, "Error")
        
        if self.check_broken and self.pages:
            self._check_broken_links(progress_callback)
        
        return self.pages
    
    def _check_broken_links(self, progress_callback=None):
        all_links_to_check = []
        for page in self.pages:
            for link in page.outgoing_links:
                if link not in self.visited and link not in [l[0] for l in all_links_to_check]:
                    all_links_to_check.append((link, page.url, page.outgoing_anchors.get(link, "")))
        
        if not all_links_to_check:
            return
        
        with httpx.Client(timeout=15, follow_redirects=False, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }) as client:
            total = len(all_links_to_check)
            for idx, (link, src, anchor) in enumerate(all_links_to_check):
                try:
                    if link in self.url_to_status:
                        status, _ = self.url_to_status[link]
                    else:
                        resp = client.head(link, timeout=10)
                        status = resp.status_code
                        self.url_to_status[link] = (status, "Checked")
                        
                        if status in (405, 501):
                            resp = client.get(link, timeout=10)
                            status = resp.status_code
                            self.url_to_status[link] = (status, "Checked")
                    
                    if status >= 400:
                        error_type = "Broken (404/Not Found)" if status == 404 else f"Server Error ({status})"
                        self.broken_links.append(BrokenLink(
                            source_url=src,
                            target_url=link,
                            anchor_text=anchor,
                            status_code=status,
                            error_type=error_type
                        ))
                except Exception:
                    self.broken_links.append(BrokenLink(
                        source_url=src,
                        target_url=link,
                        anchor_text=anchor,
                        status_code=0,
                        error_type="Unreachable/Timeout"
                    ))
                
                if progress_callback and idx % 5 == 0:
                    progress_callback(idx, total, f"Checking links... {link[:50]}")

# ========== NLP ENGINE ==========
class NLPEngine:
    def __init__(self):
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
    
    def embed_pages(self, pages: List[Page]):
        texts = []
        for p in pages:
            snippet = p.body_text[:700]
            texts.append(f"{p.title}. {p.h1}. {snippet}")
        return self.encoder.encode(texts, show_progress_bar=False)
    
    def extract_key_phrases(self, text: str, top_n: int = 10) -> List[str]:
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text.split()
        
        stopwords = set(['the','a','an','is','are','was','were','be','been','being',
                        'have','has','had','do','does','did','will','would','could',
                        'should','may','might','must','shall','can','need','dare',
                        'ought','used','to','of','in','for','on','with','at','by',
                        'from','as','into','through','during','before','after',
                        'above','below','between','under','and','but','or','yet','so',
                        'if','because','although','though','while','where','when',
                        'that','which','who','whom','whose','what','this','these',
                        'those','i','me','my','myself','we','our','ours','ourselves',
                        'you','your','yours','yourself','yourselves','he','him','his',
                        'himself','she','her','hers','herself','it','its','itself',
                        'they','them','their','theirs','themselves','what','which',
                        'who','whom','this','that','these','those','am','is','are',
                        'was','were','be','been','being','have','has','had','having',
                        'do','does','did','doing','a','an','the','and','but','if',
                        'or','because','as','until','while','of','at','by','for',
                        'with','about','against','between','into','through','during',
                        'before','after','above','below','to','from','up','down',
                        'in','out','on','off','over','under','again','further','then','once'])
        
        phrases = []
        for n in [4, 3, 2]:
            for i in range(len(words) - n + 1):
                phrase_words = words[i:i+n]
                if phrase_words[0] in stopwords or phrase_words[-1] in stopwords:
                    continue
                if any(w.isdigit() for w in phrase_words):
                    continue
                if any(len(w) < 3 for w in phrase_words):
                    continue
                phrase = " ".join(phrase_words)
                if phrase not in phrases:
                    phrases.append(phrase)
        
        scored = []
        for phrase in phrases[:50]:
            count = text.count(phrase)
            if count >= 2:
                scored.append((phrase, count))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return [p[0] for p in scored[:top_n]]
    
    def extract_anchor_candidates(self, source: Page, target: Page, top_n: int = 3) -> Tuple[List[str], str]:
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', source.body_text) if len(p.strip()) > 40]
        if not paragraphs:
            paragraphs = re.split(r'(?<=[.!?])\s+', source.body_text)
            paragraphs = [p.strip() for p in paragraphs if len(p.strip()) > 40]
        
        if not paragraphs:
            return [], ""
        
        target_text = f"{target.title}. {target.h1}. {target.body_text[:300]}"
        target_emb = self.encoder.encode([target_text])
        
        para_embs = self.encoder.encode(paragraphs)
        sims = cosine_similarity(para_embs, target_emb).flatten()
        
        best_idx = sims.argmax()
        best_para = paragraphs[best_idx]
        
        sentences = re.split(r'(?<=[.!?])\s+', best_para)
        candidates = []
        
        for sent in sentences:
            if len(sent) < 20:
                continue
            words = sent.split()
            for i in range(len(words) - 2):
                for j in range(i+3, min(i+6, len(words)+1)):
                    phrase = " ".join(words[i:j])
                    if len(phrase) < 15 or len(phrase) > 60:
                        continue
                    p_emb = self.encoder.encode([phrase])
                    sim = cosine_similarity(p_emb, target_emb)[0][0]
                    candidates.append((phrase, sim, sent))
        
        if not candidates:
            key_phrases = self.extract_key_phrases(target.body_text, top_n=5)
            for kp in key_phrases:
                if kp.lower() in best_para.lower():
                    idx = best_para.lower().find(kp.lower())
                    context = best_para[max(0, idx-60):idx+len(kp)+60]
                    return [kp], context
            return [target.title[:40]], best_para[:150]
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        seen = set()
        final = []
        for phrase, sim, sent in candidates:
            clean = phrase.lower().strip()
            if clean not in seen and len(final) < top_n:
                seen.add(clean)
                final.append(phrase)
        
        context = best_para[max(0, best_para.lower().find(final[0].lower())-80): 
                           best_para.lower().find(final[0].lower())+len(final[0])+80] if final else best_para[:160]
        
        return final, context

# ========== SUGGESTION ENGINE ==========
class SuggestionEngine:
    def __init__(self, nlp: NLPEngine):
        self.nlp = nlp
    
    def generate(self, pages: List[Page], embeddings: np.ndarray, max_per_source: int = 5) -> List[LinkSuggestion]:
        sim_matrix = cosine_similarity(embeddings)
        suggestions = []
        
        for i in range(len(pages)):
            for j in range(len(pages)):
                if i == j:
                    continue
                
                score = float(sim_matrix[i][j])
                if score < 0.38:
                    continue
                
                source = pages[i]
                target = pages[j]
                
                if target.url in source.outgoing_links:
                    continue
                
                if target.noindex:
                    continue
                
                anchors, context = self.nlp.extract_anchor_candidates(source, target, top_n=3)
                if not anchors:
                    continue
                
                priority = score * (1 + len(source.body_text) / 5000) * (1 + len(target.body_text) / 3000)
                priority = min(priority, 1.0)
                
                suggestions.append(LinkSuggestion(
                    source_url=source.url,
                    source_title=source.title or source.h1 or source.url,
                    target_url=target.url,
                    target_title=target.title or target.h1 or target.url,
                    similarity=score,
                    anchors=anchors,
                    context=context,
                    placement_paragraph=context,
                    priority_score=round(priority, 3)
                ))
        
        suggestions.sort(key=lambda x: x.priority_score, reverse=True)
        
        source_counts = defaultdict(int)
        filtered = []
        for s in suggestions:
            if source_counts[s.source_url] < max_per_source:
                filtered.append(s)
                source_counts[s.source_url] += 1
        
        return filtered

# ========== AUDIT ENGINE ==========
class AuditEngine:
    def __init__(self, nlp: NLPEngine):
        self.nlp = nlp
    
    def full_audit(self, pages: List[Page], embeddings: np.ndarray, broken_links: List[BrokenLink], crawler: SiteCrawler) -> List[AuditIssue]:
        issues = []
        url_map = {p.url: p for p in pages}
        
        for bl in broken_links:
            issues.append(AuditIssue(
                issue_type="Broken Link",
                severity="High",
                url=bl.source_url,
                target_url=bl.target_url,
                description=f"Link to '{bl.target_url[:60]}...' returns {bl.status_code or 'timeout'}. Anchor text: '{bl.anchor_text[:50]}'",
                fix="Remove the link or update it to the correct URL. Check for typos in the href."
            ))
        
        all_incoming = defaultdict(int)
        for p in pages:
            for link in p.outgoing_links:
                all_incoming[link] += 1
        
        for p in pages:
            if p.url not in all_incoming and p.url != pages[0].url and not p.noindex:
                idx = pages.index(p)
                sims = []
                for i, other in enumerate(pages):
                    if i != idx:
                        sim = float(cosine_similarity([embeddings[idx]], [embeddings[i]])[0][0])
                        sims.append((other.url, other.title or other.h1, sim))
                sims.sort(key=lambda x: x[2], reverse=True)
                top = sims[:3]
                
                issues.append(AuditIssue(
                    issue_type="Orphan Page",
                    severity="High",
                    url=p.url,
                    description=f"Zero internal links point to this page. Search engines may not discover it.",
                    fix=f"Add links from: {', '.join([t[1][:40] for t in top if t[1]])}",
                    metric_value="0 incoming links"
                ))
        
        for p in pages:
            if len(p.outgoing_links) > 80:
                issues.append(AuditIssue(
                    issue_type="Link Dilution",
                    severity="Medium",
                    url=p.url,
                    description=f"Page has {len(p.outgoing_links)} outgoing internal links. Link equity is heavily diluted.",
                    fix="Reduce to 40-60 high-quality internal links. Remove navigation-heavy duplicate links.",
                    metric_value=f"{len(p.outgoing_links)} links"
                ))
        
        anchor_counts = defaultdict(lambda: defaultdict(int))
        for p in pages:
            for link, anchor in p.outgoing_anchors.items():
                clean = anchor.lower().strip()
                if len(clean) > 3 and clean != '[image/no-text]':
                    anchor_counts[clean][p.url] += 1
        
        for anchor, sources in anchor_counts.items():
            if len(sources) >= 3 and len(anchor.split()) >= 2:
                if not any(w in anchor for w in ['click', 'here', 'read', 'more', 'learn', 'about', 'page', 'website']):
                    issues.append(AuditIssue(
                        issue_type="Over-Optimized Anchor Text",
                        severity="Medium",
                        url=list(sources.keys())[0],
                        description=f"Anchor text '{anchor[:50]}' used {len(sources)} times across site. Risk of Google penalty.",
                        fix="Vary anchor text. Use partial matches, branded terms, or natural phrases like 'learn more about [topic]'.",
                        metric_value=f"Used {len(sources)} times"
                    ))
        
        for p in pages:
            if not p.meta_desc or len(p.meta_desc) < 10:
                issues.append(AuditIssue(
                    issue_type="Missing Meta Description",
                    severity="Low",
                    url=p.url,
                    description="Meta description is missing or too short. Affects CTR in search results.",
                    fix=f"Add a compelling meta description (150-160 chars) summarizing: {p.h1 or p.title}",
                    metric_value=f"{len(p.meta_desc)} chars"
                ))
        
        title_groups = defaultdict(list)
        for p in pages:
            if p.title:
                title_groups[p.title.lower()].append(p.url)
        for title, urls in title_groups.items():
            if len(urls) > 1:
                issues.append(AuditIssue(
                    issue_type="Duplicate Title Tag",
                    severity="Medium",
                    url=urls[0],
                    description=f"Title '{title[:60]}' is used on {len(urls)} pages. Confuses search engines.",
                    fix="Write unique, descriptive titles for each page based on its specific content.",
                    metric_value=f"{len(urls)} pages"
                ))
        
        for p in pages:
            if p.noindex and p.outgoing_links:
                issues.append(AuditIssue(
                    issue_type="Noindex Page Wasting Links",
                    severity="Low",
                    url=p.url,
                    description="This page is set to noindex but has outgoing internal links. Link equity is wasted.",
                    fix="Either remove the noindex tag (if page should rank) or remove internal links pointing from this page."
                ))
        
        for p in pages:
            for link in p.outgoing_links:
                if link in url_map:
                    target = url_map[link]
                    idx_s = pages.index(p)
                    idx_t = pages.index(target)
                    sim = float(cosine_similarity([embeddings[idx_s]], [embeddings[idx_t]])[0][0])
                    if sim < 0.20:
                        issues.append(AuditIssue(
                            issue_type="Irrelevant Internal Link",
                            severity="Low",
                            url=p.url,
                            target_url=link,
                            description=f"Links to '{target.title[:50]}' but content relevance is only {sim:.0%}.",
                            fix="Replace with a more topically related page, or remove if not useful for users."
                        ))
        
        for p in pages:
            if p.canonical and p.canonical != p.url and p.canonical != p.url + '/':
                issues.append(AuditIssue(
                    issue_type="Canonical Mismatch",
                    severity="Low",
                    url=p.url,
                    description=f"Canonical points to {p.canonical} which differs from this URL.",
                    fix="Ensure canonical tags are self-referencing unless you intentionally want to consolidate signals."
                ))
        
        for p in pages:
            if p.response_time_ms > 3000:
                issues.append(AuditIssue(
                    issue_type="Slow Page Response",
                    severity="Low",
                    url=p.url,
                    description=f"Page took {p.response_time_ms:.0f}ms to respond. May affect crawl budget.",
                    fix="Optimize images, reduce server response time, enable caching, or use a CDN.",
                    metric_value=f"{p.response_time_ms:.0f}ms"
                ))
        
        for p in pages:
            if not p.h1:
                issues.append(AuditIssue(
                    issue_type="Missing H1 Tag",
                    severity="Medium",
                    url=p.url,
                    description="Page has no H1 heading. H1s are critical for SEO and accessibility.",
                    fix=f"Add an H1 tag that describes the page topic. Suggested: {p.title[:60] if p.title else 'Main Topic Heading'}"
                ))
        
        severity_order = {"High": 0, "Medium": 1, "Low": 2}
        issues.sort(key=lambda x: severity_order.get(x.severity, 3))
        
        return issues

# ========== SILO / CLUSTER ENGINE ==========
class SiloEngine:
    def __init__(self, nlp: NLPEngine):
        self.nlp = nlp
    
    def build_silos(self, pages: List[Page], embeddings: np.ndarray, n_clusters: int = 0) -> Dict[str, List[Page]]:
        n = len(pages)
        if n < 4:
            return {"All Pages": pages}
        
        if n_clusters == 0:
            n_clusters = min(max(2, n // 8), 8)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        silos = defaultdict(list)
        for page, label in zip(pages, labels):
            silos[f"Topic Cluster {label + 1}"].append(page)
        
        renamed = {}
        for cluster_name, cluster_pages in silos.items():
            all_text = " ".join([p.h1 + " " + p.title for p in cluster_pages])
            keywords = self.nlp.extract_key_phrases(all_text, top_n=3)
            if keywords:
                new_name = keywords[0].title()
            else:
                new_name = cluster_name
            renamed[new_name] = cluster_pages
        
        return renamed

# ========== AUTHORITY & DEPTH ENGINE ==========
class MetricsEngine:
    def calculate_metrics(self, pages: List[Page], start_url: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        incoming_counts = defaultdict(int)
        outgoing_counts = {}
        for p in pages:
            outgoing_counts[p.url] = len(p.outgoing_links)
            for link in p.outgoing_links:
                incoming_counts[link] += 1
        
        depths = {start_url: 0}
        queue = [start_url]
        visited_depth = {start_url}
        
        while queue:
            current = queue.pop(0)
            current_page = None
            for p in pages:
                if p.url == current:
                    current_page = p
                    break
            if current_page:
                for link in current_page.outgoing_links:
                    if link not in visited_depth:
                        visited_depth.add(link)
                        depths[link] = depths[current] + 1
                        queue.append(link)
        
        data = []
        for p in pages:
            data.append({
                "URL": p.url,
                "Title": p.title[:60] if p.title else "",
                "H1": p.h1[:60] if p.h1 else "",
                "Word Count": p.word_count,
                "Outgoing Links": outgoing_counts.get(p.url, 0),
                "Incoming Links": incoming_counts.get(p.url, 0),
                "Click Depth": depths.get(p.url, "N/A"),
                "Response Time (ms)": p.response_time_ms,
                "Noindex": p.noindex,
                "Meta Description Length": len(p.meta_desc),
            })
        
        df = pd.DataFrame(data)
        
        anchor_data = []
        for p in pages:
            for link, anchor in p.outgoing_anchors.items():
                if anchor and anchor != '[image/no-text]':
                    anchor_data.append({
                        "Source": p.url,
                        "Target": link,
                        "Anchor Text": anchor,
                        "Anchor Length": len(anchor)
                    })
        
        anchor_df = pd.DataFrame(anchor_data)
        
        return df, anchor_df

# ========== STREAMLIT UI ==========
st.markdown('<div class="main-header">🔍 SEO Internal Linking & Audit Suite</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Pick the tools you need. Run only what you want. Save time.</div>', unsafe_allow_html=True)

if 'results' not in st.session_state:
    st.session_state.results = None
if 'analyzing' not in st.session_state:
    st.session_state.analyzing = False
if 'selected_tools' not in st.session_state:
    st.session_state.selected_tools = []

# SIDEBAR - TOOL SELECTION
with st.sidebar:
    st.header("🛠️ Select Your Tools")
    st.markdown("Choose which modules to run. Faster = fewer modules.")
    st.markdown("---")
    
    preset = st.radio("Quick Preset", [
        "Custom (pick below)",
        "Full Audit (all tools)",
        "Broken Links Only",
        "Link Opportunities Only",
        "SEO Health Check"
    ], index=0)
    
    st.markdown("---")
    st.markdown("**Or pick individual tools:**")
    
    if preset == "Custom (pick below)" or preset == "Full Audit (all tools)":
        if preset == "Full Audit (all tools)":
            run_broken = True
            run_suggestions = True
            run_audit = True
            run_silos = True
            run_metrics = True
            st.info("All 5 modules selected")
        else:
            run_broken = st.checkbox("💔 Broken Link Checker", value=True, help="Find 404s, timeouts, server errors")
            run_suggestions = st.checkbox("🔗 Smart Link Suggestions", value=True, help="AI finds contextual link opportunities with anchor text")
            run_audit = st.checkbox("⚠️ SEO Issue Audit", value=True, help="Orphan pages, dilution, meta issues, H1s, etc.")
            run_silos = st.checkbox("🏷️ Topic Cluster Mapper", value=True, help="AI groups pages into content silos")
            run_metrics = st.checkbox("📈 Page Metrics & Authority", value=True, help="Incoming/outgoing links, click depth, anchor distribution")
    elif preset == "Broken Links Only":
        run_broken = True
        run_suggestions = False
        run_audit = False
        run_silos = False
        run_metrics = False
        st.success("Only Broken Links will run (~1-3 min)")
    elif preset == "Link Opportunities Only":
        run_broken = False
        run_suggestions = True
        run_audit = False
        run_silos = False
        run_metrics = False
        st.success("Only Link Suggestions will run (~3-5 min)")
    elif preset == "SEO Health Check":
        run_broken = True
        run_suggestions = False
        run_audit = True
        run_silos = False
        run_metrics = True
        st.success("Broken Links + SEO Audit + Metrics will run (~2-4 min)")
    
    st.markdown("---")
    max_pages = st.slider("Max pages to crawl", 10, 150, 50, help="Higher = more thorough but slower. Free tier works best under 80.")
    st.markdown("---")
    st.caption("v3.2 | Built with Streamlit + AI")

selected_tools = {
    'broken': run_broken,
    'suggestions': run_suggestions,
    'audit': run_audit,
    'silos': run_silos,
    'metrics': run_metrics
}

with st.container(border=True):
    cols = st.columns([4, 1])
    with cols[0]:
        site_url = st.text_input("Enter your website URL", placeholder="https://www.yoursite.com", label_visibility="collapsed")
    with cols[1]:
        analyze_btn = st.button("🚀 Run Selected Tools", type="primary", use_container_width=True, disabled=st.session_state.analyzing)

if analyze_btn:
    if not site_url or not site_url.startswith(('http://', 'https://')):
        st.error("Please enter a full URL starting with https://")
    else:
        st.session_state.analyzing = True
        st.session_state.results = None
        st.session_state.selected_tools = selected_tools
        st.rerun()

# ========== MODULAR ANALYSIS EXECUTION ==========
if st.session_state.analyzing and st.session_state.results is None:
    tools = st.session_state.selected_tools
    try:
        progress_container = st.container()
        with progress_container:
            active_modules = [k for k,v in tools.items() if v]
            st.info(f"Running {len(active_modules)} module(s). Please keep this page open.")
            
            status_text = st.empty()
            progress_bar = st.progress(0)
            log_box = st.empty()
            logs = []
            
            total_steps = 1
            if tools['broken']: total_steps += 1
            if tools['suggestions'] or tools['audit'] or tools['silos'] or tools['metrics']: total_steps += 1
            if tools['suggestions']: total_steps += 1
            if tools['audit']: total_steps += 1
            if tools['silos']: total_steps += 1
            if tools['metrics']: total_steps += 1
            
            step_counter = 0
            
            def show_progress(msg):
                global step_counter
                step_counter += 1
                pct = min(step_counter / max(total_steps, 1), 1.0)
                progress_bar.progress(pct)
                status_text.text(f"Step {step_counter}/{total_steps}: {msg[:70]}...")
                logs.append(f"[{step_counter}/{total_steps}] {msg}")
                log_box.code("\n".join(logs[-10:]), language="text")
            
            show_progress("Crawling your website...")
            crawler = SiteCrawler(site_url, max_pages, check_broken=tools['broken'])
            pages = crawler.crawl(progress_callback=lambda c,t,m: None)
            
            if len(pages) < 2:
                st.error("Could not crawl enough pages. Check your URL, robots.txt, or try adding/removing www.")
                st.session_state.analyzing = False
                st.stop()
            
            results = {
                'pages': pages,
                'total_pages': len(pages),
                'site_url': site_url,
                'crawler': crawler,
                'broken_links': [],
                'suggestions': [],
                'issues': [],
                'silos': {},
                'metrics_df': pd.DataFrame(),
                'anchor_df': pd.DataFrame(),
                'tools_run': tools
            }
            
            if tools['broken']:
                results['broken_links'] = crawler.broken_links
                show_progress(f"Found {len(crawler.broken_links)} broken links")
            
            needs_ai = tools['suggestions'] or tools['audit'] or tools['silos'] or tools['metrics']
            
            if needs_ai:
                show_progress("Loading AI model (one-time download)...")
                nlp = NLPEngine()
                show_progress("Analyzing page topics with AI...")
                embeddings = nlp.embed_pages(pages)
                
                if tools['suggestions']:
                    show_progress("Finding contextual link opportunities...")
                    suggester = SuggestionEngine(nlp)
                    results['suggestions'] = suggester.generate(pages, embeddings, max_per_source=5)
                    show_progress(f"Found {len(results['suggestions'])} link suggestions")
                
                if tools['audit']:
                    show_progress("Running SEO audit...")
                    auditor = AuditEngine(nlp)
                    results['issues'] = auditor.full_audit(pages, embeddings, crawler.broken_links, crawler)
                    show_progress(f"Audit complete — {len(results['issues'])} issues found")
                
                if tools['silos']:
                    show_progress("Building topic clusters...")
                    silo_engine = SiloEngine(nlp)
                    results['silos'] = silo_engine.build_silos(pages, embeddings)
                    show_progress(f"Created {len(results['silos'])} topic clusters")
                
                if tools['metrics']:
                    show_progress("Calculating page metrics...")
                    metrics_engine = MetricsEngine()
                    results['metrics_df'], results['anchor_df'] = metrics_engine.calculate_metrics(pages, crawler.normalize(site_url))
                    show_progress("Metrics calculated")
            
            show_progress("All done!")
            
            st.session_state.results = results
            st.session_state.analyzing = False
            st.rerun()
            
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.session_state.analyzing = False

# ========== RESULTS DASHBOARD ==========
if st.session_state.results:
    res = st.session_state.results
    tools = res['tools_run']
    
    st.divider()
    st.subheader("📊 Results Dashboard")
    
    metrics_to_show = []
    if tools['broken']:
        metrics_to_show.append(("Broken Links", len(res['broken_links']), "#dc2626"))
    if tools['suggestions']:
        metrics_to_show.append(("Link Opportunities", len(res['suggestions']), "#2563eb"))
    if tools['audit']:
        high_count = len([i for i in res['issues'] if i.severity == 'High'])
        metrics_to_show.append(("High Priority Issues", high_count, "#ea580c"))
    if tools['silos']:
        metrics_to_show.append(("Topic Clusters", len(res['silos']), "#059669"))
    metrics_to_show.append(("Pages Crawled", res['total_pages'], "#0f172a"))
    
    cols = st.columns(len(metrics_to_show))
    for col, (label, val, color) in zip(cols, metrics_to_show):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:{color}">{val}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)
    
    st.divider()
    
    tab_labels = []
    if tools['suggestions']:
        tab_labels.append("🔗 Link Suggestions")
    if tools['broken']:
        tab_labels.append("💔 Broken Links")
    if tools['audit']:
        tab_labels.append("⚠️ SEO Issues")
    if tools['metrics']:
        tab_labels.append("📈 Page Metrics")
    if tools['silos']:
        tab_labels.append("🏷️ Topic Clusters")
    tab_labels.append("📥 Export Data")
    
    tabs = st.tabs(tab_labels)
    tab_idx = 0
    
    if tools['suggestions']:
        with tabs[tab_idx]:
            tab_idx += 1
            if not res['suggestions']:
                st.success("No new link suggestions! Your internal linking is already comprehensive.")
            else:
                st.markdown(f"**{len(res['suggestions'])} AI-generated contextual link opportunities**")
                st.caption("Each card shows: source page → target page, 3 anchor text options, and the exact sentence to edit.")
                
                fcol1, fcol2 = st.columns([1, 3])
                with fcol1:
                    min_sim = st.slider("Min relevance", 0.0, 1.0, 0.38, 0.05)
                with fcol2:
                    sources = ["All Pages"] + sorted(list(set([s.source_url for s in res['suggestions']])))
                    selected_src = st.selectbox("Filter by source page", sources)
                
                filtered = [s for s in res['suggestions'] if s.similarity >= min_sim]
                if selected_src != "All Pages":
                    filtered = [s for s in filtered if s.source_url == selected_src]
                
                st.markdown(f"Showing **{len(filtered)}** suggestions")
                
                for i, sug in enumerate(filtered):
                    with st.container(border=True):
                        cols = st.columns([3, 2])
                        with cols[0]:
                            st.markdown(f"**Source:** [{sug.source_title or sug.source_url}]({sug.source_url})")
                            st.markdown(f"**Target:** [{sug.target_title or sug.target_url}]({sug.target_url})")
                            st.caption(f"Relevance: {sug.similarity:.0%} | Priority Score: {sug.priority_score:.2f}")
                        with cols[1]:
                            st.markdown("**Suggested Anchor Text:**")
                            for anchor in sug.anchors:
                                st.markdown(f'<span class="anchor-pill">{anchor}</span>', unsafe_allow_html=True)
                        
                        with st.expander("Show Context & Action Steps"):
                            st.markdown("**Where to place the link:**")
                            st.markdown(f'<div class="context-box">...{sug.context}...</div>', unsafe_allow_html=True)
                            st.markdown("---")
                            alt = sug.anchors[1] if len(sug.anchors) > 1 else sug.anchors[0]
                            st.markdown(f"""
                            **Action Plan:**
                            1. Open your CMS and edit: `{sug.source_url}`
                            2. Find this section in your content
                            3. Select this text: **"{sug.anchors[0]}"**
                            4. Add a hyperlink to: `{sug.target_url}`
                            5. Save and publish
                            
                            **Pro tip:** If "{sug.anchors[0]}" doesn't feel natural, try "{alt}" instead.
                            """)
    
    if tools['broken']:
        with tabs[tab_idx]:
            tab_idx += 1
            if not res['broken_links']:
                st.success("No broken links found! All your internal links are healthy.")
            else:
                st.markdown(f"**{len(res['broken_links'])} broken links detected**")
                st.warning("These hurt user experience and waste crawl budget. Fix them immediately.")
                
                for bl in res['broken_links']:
                    with st.container(border=True):
                        st.markdown(f'<div class="card card-broken">', unsafe_allow_html=True)
                        st.markdown(f"**{bl.error_type}** (Status: {bl.status_code or 'Timeout'})")
                        st.markdown(f"**Source page:** `{bl.source_url}`")
                        st.markdown(f"**Broken URL:** `{bl.target_url}`")
                        st.markdown(f"**Anchor text:** '{bl.anchor_text}'")
                        st.info("**Fix:** Remove this link or replace with the correct URL. Check for typos.")
                        st.markdown('</div>', unsafe_allow_html=True)
    
    if tools['audit']:
        with tabs[tab_idx]:
            tab_idx += 1
            if not res['issues']:
                st.success("Perfect score! No SEO issues detected.")
            else:
                st.markdown(f"**{len(res['issues'])} issues found** — prioritize High and Medium first.")
                
                sev_filter = st.multiselect("Show priorities", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
                type_filter = st.multiselect("Filter by issue type", 
                    sorted(list(set([i.issue_type for i in res['issues']]))),
                    default=sorted(list(set([i.issue_type for i in res['issues']]))))
                
                filtered_issues = [i for i in res['issues'] if i.severity in sev_filter and i.issue_type in type_filter]
                
                for issue in filtered_issues:
                    css_map = {"High": "card-orphan", "Medium": "card-anchor", "Low": "card-dilution"}
                    css = css_map.get(issue.severity, "")
                    icon = "🔴" if issue.severity == "High" else "🟠" if issue.severity == "Medium" else "🔵"
                    
                    with st.container(border=True):
                        st.markdown(f'<div class="card {css}">', unsafe_allow_html=True)
                        st.markdown(f"{icon} **{issue.issue_type}** | {issue.severity} Priority", unsafe_allow_html=True)
                        st.markdown(f"**Page:** `{issue.url}`")
                        if issue.target_url:
                            st.markdown(f"**Target:** `{issue.target_url}`")
                        if issue.metric_value:
                            st.markdown(f"**Metric:** `{issue.metric_value}`")
                        st.markdown(f"**Problem:** {issue.description}")
                        st.success(f"**Fix:** {issue.fix}")
                        st.markdown('</div>', unsafe_allow_html=True)
    
    if tools['metrics']:
        with tabs[tab_idx]:
            tab_idx += 1
            st.markdown("**Complete page-level data** — sort, search, and analyze.")
            
            st.dataframe(
                res['metrics_df'],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "URL": st.column_config.LinkColumn("URL"),
                    "Title": st.column_config.TextColumn("Title", width="medium"),
                    "Incoming Links": st.column_config.NumberColumn("Inbound Links", help="How many pages link TO this page"),
                    "Outgoing Links": st.column_config.NumberColumn("Outbound Links", help="How many links FROM this page"),
                    "Click Depth": st.column_config.NumberColumn("Depth", help="Clicks from homepage"),
                }
            )
            
            st.divider()
            st.markdown("**Anchor Text Distribution**")
            if not res['anchor_df'].empty:
                st.dataframe(res['anchor_df'], use_container_width=True, hide_index=True)
                
                st.markdown("**Most frequently used anchor texts:**")
                anchor_counts = res['anchor_df']['Anchor Text'].str.lower().value_counts().head(10)
                st.bar_chart(anchor_counts)
            else:
                st.info("No anchor text data available.")
    
    if tools['silos']:
        with tabs[tab_idx]:
            tab_idx += 1
            st.markdown("**AI-Generated Topic Clusters**")
            st.caption("Pages are grouped by semantic similarity. Each cluster should have a pillar page linking to all cluster pages.")
            
            for cluster_name, cluster_pages in res['silos'].items():
                with st.expander(f"{cluster_name} ({len(cluster_pages)} pages)"):
                    cluster_urls = {p.url for p in cluster_pages}
                    internal_counts = {}
                    for p in cluster_pages:
                        count = sum(1 for link in p.outgoing_links if link in cluster_urls)
                        internal_counts[p.url] = count
                    
                    pillar = max(internal_counts.items(), key=lambda x: x[1])[0] if internal_counts else cluster_pages[0].url
                    
                    st.markdown(f"**Suggested Pillar Page:** `{pillar}`")
                    st.markdown("**Pages in this cluster:**")
                    
                    for p in cluster_pages:
                        is_pillar = "PILLAR" if p.url == pillar else ""
                        st.markdown(f"- [{p.title or p.h1 or p.url}]({p.url}) {is_pillar}")
                    
                    st.markdown("---")
                    st.markdown("**Interlinking Strategy:**")
                    st.markdown(f"1. Make **{pillar}** your pillar page with links to all other {len(cluster_pages)-1} cluster pages")
                    st.markdown(f"2. Link every cluster page back to **{pillar}** using varied anchor text")
                    st.markdown(f"3. Cross-link related cluster pages where contextually relevant")
    
    with tabs[tab_idx]:
        st.subheader("Download Reports")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if tools['suggestions'] and res['suggestions']:
                sug_df = pd.DataFrame([{
                    "Source URL": s.source_url,
                    "Source Title": s.source_title,
                    "Target URL": s.target_url,
                    "Target Title": s.target_title,
                    "Relevance Score": s.similarity,
                    "Priority Score": s.priority_score,
                    "Anchor Option 1": s.anchors[0] if len(s.anchors) > 0 else "",
                    "Anchor Option 2": s.anchors[1] if len(s.anchors) > 1 else "",
                    "Anchor Option 3": s.anchors[2] if len(s.anchors) > 2 else "",
                    "Context Snippet": s.context
                } for s in res['suggestions']])
                st.download_button("Link Suggestions (CSV)", sug_df.to_csv(index=False), "link_suggestions.csv", "text/csv", use_container_width=True)
            
            if tools['audit'] and res['issues']:
                issues_df = pd.DataFrame([{
                    "Issue Type": i.issue_type,
                    "Severity": i.severity,
                    "URL": i.url,
                    "Target URL": i.target_url or "",
                    "Description": i.description,
                    "Fix Instructions": i.fix,
                    "Metric": i.metric_value or ""
                } for i in res['issues']])
                st.download_button("SEO Issues (CSV)", issues_df.to_csv(index=False), "seo_issues.csv", "text/csv", use_container_width=True)
        
        with col2:
            if tools['broken'] and res['broken_links']:
                broken_df = pd.DataFrame([{
                    "Source URL": b.source_url,
                    "Broken URL": b.target_url,
                    "Anchor Text": b.anchor_text,
                    "Status Code": b.status_code,
                    "Error Type": b.error_type
                } for b in res['broken_links']])
                st.download_button("Broken Links (CSV)", broken_df.to_csv(index=False), "broken_links.csv", "text/csv", use_container_width=True)
            
            if tools['metrics'] and not res['metrics_df'].empty:
                st.download_button("Page Metrics (CSV)", res['metrics_df'].to_csv(index=False), "page_metrics.csv", "text/csv", use_container_width=True)
        
        active_count = sum(1 for v in tools.values() if v)
        if active_count >= 2:
            st.divider()
            st.markdown("**Combined Excel Report**")
            
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                if tools['suggestions'] and res['suggestions']:
                    sug_df.to_excel(writer, sheet_name='Link Suggestions', index=False)
                if tools['audit'] and res['issues']:
                    issues_df.to_excel(writer, sheet_name='SEO Issues', index=False)
                if tools['broken'] and res['broken_links']:
                    broken_df.to_excel(writer, sheet_name='Broken Links', index=False)
                if tools['metrics'] and not res['metrics_df'].empty:
                    res['metrics_df'].to_excel(writer, sheet_name='Page Metrics', index=False)
                if tools['metrics'] and not res['anchor_df'].empty:
                    res['anchor_df'].to_excel(writer, sheet_name='Anchor Texts', index=False)
            
            st.download_button(
                label="Download Full Excel Report (.xlsx)",
                data=buffer.getvalue(),
                file_name=f"seo_audit_{res['site_url'].replace('https://','').replace('/','_')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
    
    st.divider()
    if st.button("Run New Analysis", type="secondary", use_container_width=True):
        st.session_state.results = None
        st.session_state.analyzing = False
        st.rerun()

st.divider()
st.caption("No data is stored on any server. Everything runs in your browser session and disappears when you close the page.")
