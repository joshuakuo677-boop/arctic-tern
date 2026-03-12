import Image from "next/image";
import { useState } from "react";

export function ChatHeaderLogo() {
  const [logoSrc, setLogoSrc] = useState("/arctic-tern-logo-v2.png");

  return (
    <div className="w-full px-4 pt-5 sm:px-6 sm:pt-6 lg:px-7">
      <Image
        src={logoSrc}
        alt="Arctic Tern"
        width={640}
        height={132}
        priority
        className="h-8 w-auto max-w-[180px] object-contain sm:h-9 sm:max-w-[196px]"
        onError={() => {
          if (logoSrc !== "/arctic-tern-logo.svg") {
            setLogoSrc("/arctic-tern-logo.svg");
          }
        }}
      />
    </div>
  );
}
