import { CoraRuntimeProvider } from "@/components/runtime/cora-runtime-provider";
import { Base } from "@/components/examples/base";
import { BaseConfigProvider } from "@/lib/base/config-provider";
import { defaultBaseConfig } from "@/lib/base/defaults";
import { CoraAuthBoundary } from "@/components/runtime/cora-auth";
import { CoraModelProvider } from "@/components/runtime/cora-model";

export default function Page() {
  return (
    <CoraAuthBoundary>
      <main className="h-dvh overflow-hidden">
        <BaseConfigProvider value={defaultBaseConfig}>
          <CoraModelProvider>
            <CoraRuntimeProvider>
              <Base />
            </CoraRuntimeProvider>
          </CoraModelProvider>
        </BaseConfigProvider>
      </main>
    </CoraAuthBoundary>
  );
}
