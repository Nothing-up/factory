import { formatTokens, type ContentPipelineRecord } from '../../lib/pipelinesModel';

export interface PipelinesYamlPanelProps {
  name: string;
  yamlText: string;
  setYamlText: (v: string) => void;
  yamlStatus: { ok: boolean; text: string } | null;
  onValidate: () => void;
  onCopied: () => void;
}

/**
 * Declarative zero-RCE pipeline.yaml editor panel extracted from PipelinesStudio.tsx.
 */
export function PipelinesYamlPanel({
  name,
  yamlText,
  setYamlText,
  yamlStatus,
  onValidate,
  onCopied,
}: PipelinesYamlPanelProps) {
  return (
    <section className="bench-step">
      <h2>Declarative <code>pipeline.yaml</code> (Zero-RCE)</h2>
      <p className="said">
        Version this file in Git and reuse the exact same licence-verified dataset across <b>Train From Scratch</b>{' '}
        and <b>Fine-Tune</b> (Nothing Up or Hugging Face models). Arbitrary shell <code>run:</code> keys are rejected.
      </p>
      <textarea
        value={yamlText}
        onChange={(e) => setYamlText(e.target.value)}
        rows={18}
        spellCheck={false}
        style={{
          width: '100%',
          background: '#080706',
          color: '#e8dcc4',
          border: '1px solid rgba(201, 162, 74, 0.28)',
          padding: '12px 14px',
          fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
          fontSize: 12.5,
          lineHeight: 1.55,
        }}
      />
      <div className="bench-actions" style={{ marginTop: 12 }}>
        <button type="button" className="bench-sail" onClick={onValidate}>
          Lint &amp; Validate YAML
        </button>
        <button
          type="button"
          className="bench-tool"
          onClick={() => {
            void navigator.clipboard?.writeText(yamlText);
            onCopied();
          }}
        >
          Copy YAML
        </button>
        <button
          type="button"
          className="bench-tool"
          onClick={() => {
            const blob = new Blob([yamlText], { type: 'text/yaml' });
            const a = document.createElement('a');
            a.href = URL.createObjectURL(blob);
            a.download = `${(name || 'pipeline').toLowerCase().replace(/[^a-z0-9-]+/g, '-')}.pipeline.yaml`;
            a.click();
          }}
        >
          Download .yaml
        </button>
      </div>
      {yamlStatus && <p className={yamlStatus.ok ? 'bench-ok' : 'bench-error'}>{yamlStatus.text}</p>}
    </section>
  );
}

export interface PipelinesSavedSectionProps {
  mine: ContentPipelineRecord[];
  shared: ContentPipelineRecord[];
  onEdit: (rec: ContentPipelineRecord) => void;
  onDelete: (id: string) => void;
}

/**
 * Saved user content pipelines and community shared shard packs extracted from PipelinesStudio.tsx.
 */
export function PipelinesSavedSection({ mine, shared, onEdit, onDelete }: PipelinesSavedSectionProps) {
  return (
    <>
      {mine.length > 0 && (
        <section className="bench-ships">
          <h2>Your content pipelines &amp; HF shards</h2>
          <p className="said">
            Every sharded pack below is ready to attach in Step 3 of the Beginner or Intermediate Bench.
          </p>
          <div className="bench-pipe-cards">
            {mine.map((p) => {
              const manifests = Object.entries(p.shard_manifests ?? {});
              const logs = p.stats?.logs ?? [];
              return (
                <div key={p.pipeline_id} className="bench-pipe-card">
                  <div className="bench-pipe-source-head">
                    <div>
                      <strong>{p.name}</strong>{' '}
                      <span className="bench-badge">
                        {p.region} · {p.vertical} · {p.visibility}
                      </span>
                    </div>
                    <div className="bench-teach-actions">
                      <span className={p.status === 'sharded' ? 'bench-pill-free' : 'bench-pill-paid'}>
                        {p.status === 'running' ? `Running (${p.stats?.stage ?? 'working'})…` : p.status.toUpperCase()}
                      </span>
                      <button type="button" className="bench-link-btn" onClick={() => onEdit(p)}>
                        Edit
                      </button>
                      {p.status === 'sharded' && (
                        <>
                          <a
                            className="bench-link-btn"
                            href={`/factory/scratch?mode=simple&pack=${encodeURIComponent(p.pipeline_id)}`}
                          >
                            Use in Beginner →
                          </a>
                          <a
                            className="bench-link-btn"
                            href={`/factory/scratch?mode=simple&pack=${encodeURIComponent(p.pipeline_id)}`}
                          >
                            Use in Intermediate →
                          </a>
                        </>
                      )}
                      <button type="button" className="bench-link-btn" onClick={() => onDelete(p.pipeline_id)}>
                        Delete
                      </button>
                    </div>
                  </div>

                  <div className="bench-muted" style={{ marginTop: 4 }}>
                    Licence: {p.effective_licence} · {p.sources.length} connector{p.sources.length === 1 ? '' : 's'}
                    {p.stats?.documents ? ` · ${p.stats.documents.toLocaleString()} docs` : ''}
                    {p.stats?.primary_tokens ? ` · ${formatTokens(p.stats.primary_tokens)} tokens sharded` : ''}
                  </div>

                  {p.error && <p className="bench-error">{p.error}</p>}

                  {manifests.length > 0 && (
                    <div className="bench-pipe-manifests">
                      {manifests.map(([sz, mf]) => (
                        <div key={sz} className="bench-pipe-manifest-row">
                          <code>{sz}</code>
                          <span>
                            {formatTokens(mf.tokens)} tok · {mf.chunks} chunk{mf.chunks === 1 ? '' : 's'} →{' '}
                            <code>
                              {mf.store_uri}/{mf.manifest_key}
                            </code>
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {logs.length > 0 && (
                    <details className="bench-samples" style={{ marginTop: 6 }}>
                      <summary>Pipeline build &amp; HF shard push log ({logs.length} lines)</summary>
                      <pre>{logs.join('\n')}</pre>
                    </details>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {shared.length > 0 && (
        <section className="bench-ships">
          <h2>Community shared HF shard packs</h2>
          <p className="said">Openly licensed regional and domain packs already sharded and available in the Bench.</p>
          <ul>
            {shared.map((p) => (
              <li key={p.pipeline_id}>
                <b>
                  {p.name} ({p.region} · {p.effective_licence})
                </b>
                <span>
                  {formatTokens(p.stats?.primary_tokens)} tokens · by {p.owner_username}
                </span>
                <a
                  className="bench-link-btn"
                  href={`/factory/scratch?mode=simple&pack=${encodeURIComponent(p.pipeline_id)}`}
                >
                  Use in Bench →
                </a>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}
