declare module '*.css';
declare module '*.png' {
  const src: string;
  export default src;
}
declare module '*.png?url' {
  const src: string;
  export default src;
}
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
