declare module '*.css';
declare module '*.json' {
  const value: unknown;
  export default value;
}

interface ImportMetaEnv {
  readonly PUBLIC_EDITION?: string;
  readonly [key: string]: string | boolean | undefined;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
