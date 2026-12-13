// Where the library's books come from: one display record a source key. The keys are the ones
// /api/library_browse puts in a book's `source` column (thorp/sources/). `local` is not a source: it is
// the label for books made here rather than fetched (the derived decks, probes and tasks), so the
// Library page keeps it out of its source cards and list. The catalogue's own words are in
// thorp/sources/catalog.py; this is the short form the Library page shows.

export type Region = 'United States' | 'United Kingdom' | 'Australia' | 'Canada' | 'Europe' | 'Ancient world' | 'Global' | 'Made here' | 'Other';

export const REGIONS: Region[] = ['United States', 'United Kingdom', 'Australia', 'Canada', 'Europe', 'Ancient world', 'Global', 'Made here', 'Other'];

export interface SourceInfo {
  name: string;
  holds: string;
  licence: string;
  region: Region;
  url?: string;
}

export const SOURCES: Record<string, SourceInfo> = {
  local: {
    name: 'made here',
    holds: 'made here rather than fetched: the derived decks, probes and tasks',
    licence: 'ours',
    region: 'Made here',
  },
  gutenberg: {
    name: 'Project Gutenberg',
    holds: 'transcribed public-domain books; the catalogue gives every person’s life dates',
    licence: 'public domain; Gutenberg’s own licence text stripped',
    region: 'United States',
    url: 'https://www.gutenberg.org/',
  },
  archive: {
    name: 'Internet Archive',
    holds: 'scans, item by item (the precursors); a collection can be harvested by query',
    licence: 'per item; IA’s metadata is not reliable enough for public-domain status in bulk',
    region: 'United States',
    url: 'https://archive.org/',
  },
  'common-pile-pre-1929': {
    name: 'Common Pile · pre-1929',
    holds: 'HathiTrust books printed in the US before 1929, OCR-filtered',
    licence: 'public domain in the US by printing date',
    region: 'United States',
    url: 'https://huggingface.co/datasets/common-pile/pre_1929_books_filtered',
  },
  'common-pile-loc': {
    name: 'Common Pile · Library of Congress',
    holds: 'the Library of Congress’s Selected Digitized Books, OCR-filtered',
    licence: 'CC-BY-4.0 on the compilation; per-record public domain',
    region: 'United States',
    url: 'https://huggingface.co/datasets/common-pile/library_of_congress',
  },
  blbooks: {
    name: 'British Library',
    holds: 'the British Library’s books, c.1510–1900; pages grouped into volumes',
    licence: 'CC0 1.0',
    region: 'United Kingdom',
    url: 'https://huggingface.co/datasets/TheBritishLibrary/blbooks',
  },
  incunabula: {
    name: 'Incunabula',
    holds: 'books printed 1450–1500 in the Boston Public Library’s incunabula set',
    licence: 'public-domain mark on most; ProQuest’s Early European Books and EEBO sets excluded',
    region: 'Europe',
    url: 'https://archive.org/details/bplscinc',
  },
  'perseus-latin': {
    name: 'Perseus Latin',
    holds: 'TEI editions of Latin texts from the Perseus Digital Library',
    licence: 'CC BY-SA 4.0 (Perseus Digital Library)',
    region: 'Ancient world',
    url: 'https://github.com/PerseusDL/canonical-latinLit',
  },
  'perseus-greek': {
    name: 'Perseus Greek',
    holds: 'TEI editions of Ancient Greek texts from the Perseus Digital Library',
    licence: 'CC BY-SA 4.0 (Perseus Digital Library)',
    region: 'Ancient world',
    url: 'https://github.com/PerseusDL/canonical-greekLit',
  },
  etcsl: {
    name: 'ETCSL',
    holds: 'Sumerian literary compositions with transliteration and English translation',
    licence: 'free for research and teaching; cite ETCSL (Oxford)',
    region: 'Ancient world',
    url: 'https://etcsl.orinst.ox.ac.uk/',
  },
  cdli: {
    name: 'CDLI',
    holds: 'cuneiform tablets from the Cuneiform Digital Library Initiative’s ATF dump',
    licence: 'CDLI data, open for research (CC BY-SA where stated); cite CDLI',
    region: 'Ancient world',
    url: 'https://cdli.mpiwg-berlin.mpg.de/',
  },
  americanstories: {
    name: 'AmericanStories',
    holds: 'newspaper pages from Chronicling America, 1774–1963',
    licence: 'CC-BY 4.0',
    region: 'United States',
    url: 'https://huggingface.co/datasets/dell-research-harvard/AmericanStories',
  },
  'wikipedia-simple': {
    name: 'Simple English Wikipedia',
    holds: '286,738 encyclopaedia articles in simple English, grouped into volumes by revision year',
    licence: 'CC BY-SA 4.0 (attribution and share-alike)',
    region: 'Global',
    url: 'https://simple.wikipedia.org/',
  },
  'wikipedia-en': {
    name: 'English Wikipedia',
    holds: '7.26M encyclopaedia articles, 5.3B words, written 2001 to now, grouped into volumes by revision year',
    licence: 'CC BY-SA 4.0 (attribution and share-alike)',
    region: 'Global',
    url: 'https://en.wikipedia.org/',
  },
  'us-pd-news': {
    name: 'US public-domain newspapers',
    holds: '21.3M pages from Chronicling America, 1690–1963; the 1940–1963 slice is the modern newspaper prose',
    licence: 'public domain (CC0 on the Common Corpus copy)',
    region: 'United States',
    url: 'https://huggingface.co/datasets/PleIAs/US-PD-Newspapers',
  },
  'chronicling-america': {
    name: 'Chronicling America',
    holds: 'issue-level pages from the Library of Congress, 1940–1963, public domain; the same OCR as Common Corpus’s newspaper set',
    licence: 'public domain (Library of Congress / NDNP)',
    region: 'United States',
    url: 'https://huggingface.co/datasets/Tim-Pinecone/LOC-Chronicling-America',
  },
  'gutenberg-australia': {
    name: 'Project Gutenberg Australia',
    holds: '5,000+ books public domain in Australia, including Orwell, Fitzgerald, Woolf and Miles Franklin; Australiana and 20th-century literature',
    licence: 'public domain in Australia (Project Gutenberg Australia terms)',
    region: 'Australia',
    url: 'https://gutenberg.net.au/',
  },
  'faded-page': {
    name: 'Faded Page (Canada)',
    holds: '9,217 Canadian public-domain eBooks, Project Gutenberg Canada’s active successor; Canadiana and 20th-century literature',
    licence: 'public domain in Canada (Faded Page terms)',
    region: 'Canada',
    url: 'https://www.fadedpage.com/',
  },
  'arc-corpus': {
    name: 'ARC science corpus',
    holds: 'about 14 million grade-school science sentences from the ARC release; the direct content behind ARC-Easy and ARC-Challenge',
    licence: 'CC BY-SA 4.0 (ARC / Allen Institute for AI)',
    region: 'United States',
    url: 'https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip',
  },
};

/** The order the Library page lists sources in when their sizes do not decide it: the catalogue's. */
export const SOURCE_ORDER: string[] = ['gutenberg', 'archive', 'common-pile-pre-1929', 'common-pile-loc', 'blbooks',
  'incunabula', 'perseus-latin', 'perseus-greek', 'etcsl', 'cdli', 'americanstories', 'wikipedia-simple',
  'wikipedia-en', 'us-pd-news', 'chronicling-america', 'arc-corpus', 'gutenberg-australia', 'faded-page'];

/** True for the keys that are fetched from a collection; `local` (made here) is not one. */
export const isFetchedSource = (key: string): boolean => key !== 'local';

export const sourceInfo = (key: string): SourceInfo =>
  SOURCES[key] || { name: key, holds: '', licence: '', region: 'Other' };

export const sourceName = (key: string): string => sourceInfo(key).name;

export const regionOf = (key: string): Region => sourceInfo(key).region;

export const regionName = (region: Region): string => region;
