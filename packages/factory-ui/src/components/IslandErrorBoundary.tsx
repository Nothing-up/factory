import { Component, type ComponentType, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  name?: string;
  children: ReactNode;
}
interface State {
  error: Error | null;
}

/** Shared carved error boundary for React islands so a single runtime exception renders a recoverable
 *  notice instead of blanking the page section. */
export class IslandErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[IslandErrorBoundary${this.props.name ? `:${this.props.name}` : ''}]`, error, info.componentStack);
  }

  reset = (): void => {
    this.setState({ error: null });
  };

  render(): ReactNode {
    if (!this.state.error) return this.props.children;
    return (
      <div className="lull bay" role="alert" style={{ padding: '20px 24px', margin: '12px 0' }}>
        <span className="rose" aria-hidden="true" />
        <b>{this.props.name ? `${this.props.name} could not render` : 'This section could not render'}</b>
        <span>{this.state.error.message || 'An unexpected error occurred.'}</span>
        <button type="button" className="consolbtn" onClick={this.reset} style={{ marginTop: 10 }}>
          Try again
        </button>
      </div>
    );
  }
}

export function withErrorBoundary<P extends object>(Wrapped: ComponentType<P>, name?: string): ComponentType<P> {
  const display = name || Wrapped.displayName || Wrapped.name || 'Island';
  function SafeIsland(props: P) {
    return (
      <IslandErrorBoundary name={display}>
        <Wrapped {...props} />
      </IslandErrorBoundary>
    );
  }
  SafeIsland.displayName = `Safe(${display})`;
  return SafeIsland;
}

export default IslandErrorBoundary;
