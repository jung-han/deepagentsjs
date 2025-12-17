# LangChain/LangGraph 기능 사용 가이드

deepagentsjs에서 사용하는 LangChain과 LangGraph의 핵심 기능을 정리한 문서입니다.

---

## 목차

1. [LangChain 핵심 기능](#1-langchain-핵심-기능)
2. [LangGraph 핵심 기능](#2-langgraph-핵심-기능)
3. [Middleware 시스템](#3-middleware-시스템)
4. [상태 관리 패턴](#4-상태-관리-패턴)
5. [실전 활용 예시](#5-실전-활용-예시)

---

## 1. LangChain 핵심 기능

### 1.1 createAgent()

**위치**: `langchain` 패키지
**사용**: `src/agent.ts:273`

```typescript
import { createAgent } from "langchain";

const agent = createAgent({
  model,              // LLM 모델 (Anthropic, OpenAI 등)
  systemPrompt,       // 시스템 프롬프트
  tools,              // 사용 가능한 도구 목록
  middleware,         // 미들웨어 스택
  checkpointer,       // 대화 상태 저장
  store,              // 장기 메모리 저장소
});
```

**역할**:
- ReAct 패턴(Reasoning + Acting) 기반 에이전트 생성
- 추론 → 행동 → 관찰 → 추론... 반복하여 복잡한 작업 해결
- LangGraph 기반 그래프 런타임으로 구동

**ReAct 루프 예시**:
```
1. 추론: "사용자가 날씨를 물어봤으니 search 도구를 사용해야 한다"
2. 행동: search("서울 날씨") 호출
3. 관찰: "서울은 현재 맑음, 15도" 결과 수신
4. 추론: "날씨 정보를 얻었으니 사용자에게 답변할 수 있다"
5. 최종 답변: "서울은 현재 맑고 기온은 15도입니다"
```

---

### 1.2 createMiddleware()

**위치**: `langchain` 패키지
**사용**: `src/middleware/fs.ts:503`, `src/middleware/subagents.ts:462`

```typescript
import { createMiddleware } from "langchain";

const middleware = createMiddleware({
  name: "MyMiddleware",
  stateSchema,         // 상태 스키마 정의
  tools,               // 추가할 도구들
  wrapModelCall,       // 모델 호출 전후 처리
  wrapToolCall,        // 도구 호출 전후 처리
});
```

**역할**:
- 에이전트 실행의 모든 단계를 가로채서 커스터마이징
- 프롬프트 수정, 로깅, 검증, 오류 처리 등

**주요 훅**:
- **wrapModelCall**: 모델 호출 전후에 실행
  - 시스템 프롬프트 추가/수정
  - 요청/응답 로깅
  - 모델 전환 로직

- **wrapToolCall**: 도구 호출 전후에 실행
  - 도구 결과 검증/변환
  - 오류 처리 및 재시도
  - 대용량 결과 파일로 저장 (Eviction)

---

### 1.3 tool()

**위치**: `langchain` 패키지
**사용**: 모든 도구 정의에서 사용

```typescript
import { tool } from "langchain";
import { z } from "zod";

const myTool = tool(
  async (input, config) => {
    // 도구 로직 구현
    return result;
  },
  {
    name: "my_tool",
    description: "도구 설명 (에이전트가 이를 보고 도구 선택)",
    schema: z.object({
      param1: z.string().describe("파라미터 설명"),
    }),
  }
);
```

**역할**:
- LLM이 호출할 수 있는 도구 정의
- Zod 스키마로 파라미터 검증
- description이 중요! (에이전트가 이를 보고 언제 사용할지 결정)

---

### 1.4 내장 Middleware

#### todoListMiddleware

**위치**: `langchain` 패키지
**사용**: `src/agent.ts:167`

```typescript
import { todoListMiddleware } from "langchain";

todoListMiddleware()  // write_todos 도구 자동 추가
```

**기능**:
- `write_todos` 도구 제공
- 에이전트가 복잡한 작업을 단계별로 분해하고 추적
- Claude Code의 TODO 리스트 기능과 동일한 패턴

---

#### summarizationMiddleware

**위치**: `langchain` 패키지
**사용**: `src/agent.ts:220`

```typescript
import { summarizationMiddleware } from "langchain";

summarizationMiddleware({
  model,                        // 요약에 사용할 모델
  trigger: { tokens: 170_000 }, // 토큰 임계값
  keep: { messages: 6 },        // 유지할 최근 메시지 수
})
```

**기능**:
- 토큰 제한 도달 시 대화 히스토리 자동 요약
- 최근 N개 메시지는 유지하고 이전 대화는 요약
- 장시간 대화에서 컨텍스트 오버플로우 방지

---

#### anthropicPromptCachingMiddleware

**위치**: `langchain` 패키지
**사용**: `src/agent.ts:234`

```typescript
import { anthropicPromptCachingMiddleware } from "langchain";

anthropicPromptCachingMiddleware({
  unsupportedModelBehavior: "ignore",  // 다른 모델에서는 무시
})
```

**기능**:
- Anthropic의 prompt caching 활성화
- 시스템 프롬프트와 도구 정의를 캐싱
- 응답 속도 향상 및 API 비용 90% 절감 (캐시 히트 시)

---

#### humanInTheLoopMiddleware

**위치**: `langchain` 패키지
**사용**: `src/agent.ts:256`

```typescript
import { humanInTheLoopMiddleware } from "langchain";

humanInTheLoopMiddleware({
  interruptOn: {
    write_file: true,                    // 단순 boolean
    delete_file: {                       // 상세 설정
      allowedDecisions: ["approve", "edit", "reject"],
    },
  },
})
```

**기능**:
- 민감한 도구 호출 전 사용자 승인 요청
- LangGraph의 interrupt 기능 활용
- approve/edit/reject 선택 가능

---

## 2. LangGraph 핵심 기능

### 2.1 Command

**위치**: `@langchain/langgraph` 패키지
**사용**: `src/middleware/fs.ts:231`, `src/middleware/subagents.ts:231`

```typescript
import { Command } from "@langchain/langgraph";

// 상태 업데이트를 위한 Command 객체 생성
return new Command({
  update: {
    files: { "/path/to/file": fileData },  // 파일 추가/수정
    messages: [toolMessage],                // 메시지 추가
  },
});
```

**역할**:
- LangGraph의 immutable 상태 업데이트 메커니즘
- 상태를 직접 변경하지 않고 Command를 통해 업데이트
- 여러 상태 필드를 한 번에 업데이트 가능

**왜 Command를 사용하나?**
```typescript
// ❌ 잘못된 방법 (직접 변경)
state.files["/file.txt"] = fileData;

// ✅ 올바른 방법 (Command 사용)
return new Command({
  update: { files: { "/file.txt": fileData } }
});
```

LangGraph는 상태 변경을 추적하여 undo/redo, 타임트래블 디버깅 등을 지원합니다.

---

### 2.2 getCurrentTaskInput()

**위치**: `@langchain/langgraph` 패키지
**사용**: `src/middleware/fs.ts:125`, `src/middleware/subagents.ts:437`

```typescript
import { getCurrentTaskInput } from "@langchain/langgraph";

// 도구 실행 중 현재 상태 가져오기
const currentState = getCurrentTaskInput<Record<string, unknown>>();
console.log(currentState.files);    // 현재 파일 상태
console.log(currentState.messages); // 현재 메시지 히스토리
```

**역할**:
- 현재 실행 중인 task의 상태를 가져오기
- 도구나 미들웨어에서 현재 상태에 접근할 때 사용
- config 객체를 통해 전달받는 것보다 명시적이고 타입 안전

---

### 2.3 BaseStore

**위치**: `@langchain/langgraph-checkpoint` 패키지
**사용**: Backend 시스템에서 활용

```typescript
import { InMemoryStore } from "@langchain/langgraph-checkpoint";

const agent = createDeepAgent({
  store: new InMemoryStore(),  // 장기 메모리 저장소
  backend: (config) => new StoreBackend(config),
});
```

**역할**:
- 대화 간 영구 데이터 저장 (장기 메모리)
- Namespace를 통한 데이터 분리 (user별, 작업별 등)
- Key-Value 스토어 인터페이스

**Checkpointer vs Store**:
- **Checkpointer**: 대화 상태 저장 (messages, todos 등) - 대화별
- **Store**: 장기 메모리 저장 (파일, 사용자 정보 등) - 대화 간 공유

---

### 2.4 BaseCheckpointSaver

**위치**: `@langchain/langgraph-checkpoint` 패키지
**사용**: 대화 상태 저장

```typescript
import { MemorySaver } from "@langchain/langgraph";

const agent = createDeepAgent({
  checkpointer: new MemorySaver(),  // 대화 상태 저장
});

// 대화 이어가기
await agent.invoke(
  { messages: [...] },
  { configurable: { thread_id: "user_123" } }
);
```

**역할**:
- 대화 상태 (messages, todos 등) 저장
- 대화 이어가기 (thread_id 기반)
- Human-in-the-loop에 필수 (interrupt 지점 저장)

---

## 3. Middleware 시스템

### 3.1 Middleware 실행 순서

```
Request
  ↓
Middleware 1: wrapModelCall (전처리)
  ↓
Middleware 2: wrapModelCall (전처리)
  ↓
...
  ↓
모델 호출 (LLM)
  ↓
도구 호출 결정
  ↓
Middleware N: wrapToolCall (전처리)
  ↓
도구 실행
  ↓
Middleware N: wrapToolCall (후처리)
  ↓
...
  ↓
Response
```

### 3.2 wrapModelCall 예시

```typescript
wrapModelCall: async (request, handler) => {
  // 전처리: 시스템 프롬프트 수정
  const currentPrompt = request.systemPrompt || "";
  const newPrompt = `${currentPrompt}\n\n추가 지시사항`;

  // 원본 handler 호출
  const result = await handler({
    ...request,
    systemPrompt: newPrompt,
  });

  // 후처리: 응답 로깅
  console.log("모델 응답:", result);

  return result;
}
```

### 3.3 wrapToolCall 예시 (파일시스템 미들웨어)

```typescript
wrapToolCall: async (request, handler) => {
  // 도구 실행
  const result = await handler(request);

  // 대용량 결과 체크
  if (result instanceof ToolMessage &&
      result.content.length > 80000) {

    // 파일로 저장
    const filePath = `/large_results/${request.toolCall.id}`;
    await backend.write(filePath, result.content);

    // 참조 메시지로 대체
    return new Command({
      update: {
        files: { [filePath]: fileData },
        messages: [new ToolMessage({
          content: `결과가 너무 커서 ${filePath}에 저장했습니다`,
          tool_call_id: result.tool_call_id,
        })],
      },
    });
  }

  return result;
}
```

---

## 4. 상태 관리 패턴

### 4.1 상태 스키마 정의

```typescript
import { z } from "zod/v3";
import { withLangGraph } from "@langchain/langgraph/zod";

const FilesystemStateSchema = z.object({
  files: withLangGraph(
    z.record(z.string(), FileDataSchema).default({}),
    {
      reducer: {
        fn: fileDataReducer,  // 상태 병합 로직
        schema: z.record(z.string(), FileDataSchema.nullable()),
      },
    }
  ),
});
```

**reducer 함수**:
- 기존 상태와 새 상태를 병합하는 로직
- null 값은 삭제로 처리 (파일 삭제)
- Array는 append, Object는 merge

### 4.2 상태 필터링 (서브에이전트)

```typescript
// 메인 에이전트 상태에서 서브에이전트로 전달할 필드 선택
function filterStateForSubagent(state: Record<string, unknown>) {
  const filtered: Record<string, unknown> = {};

  for (const [key, value] of Object.entries(state)) {
    // messages, todos, jumpTo는 제외 (컨텍스트 격리)
    if (!EXCLUDED_STATE_KEYS.includes(key)) {
      filtered[key] = value;  // files 등은 공유
    }
  }

  return filtered;
}
```

**컨텍스트 격리**:
- **공유**: files (파일 접근 가능)
- **격리**: messages (독립적인 대화), todos (독립적인 TODO)

---

## 5. 실전 활용 예시

### 5.1 커스텀 도구 추가

```typescript
import { tool } from "langchain";
import { z } from "zod";
import { createDeepAgent } from "deepagents";

const weatherTool = tool(
  async ({ city }) => {
    const response = await fetch(`https://api.weather.com/${city}`);
    return await response.json();
  },
  {
    name: "get_weather",
    description: "Get current weather for a city",
    schema: z.object({
      city: z.string().describe("City name"),
    }),
  }
);

const agent = createDeepAgent({
  tools: [weatherTool],
});
```

### 5.2 커스텀 서브에이전트

```typescript
const researchAgent = {
  name: "research-agent",
  description: "전문적인 리서치 수행",
  systemPrompt: "당신은 전문 연구원입니다. 체계적으로 조사하세요.",
  tools: [internetSearch, summarize],
  model: "gpt-4o",  // 서브에이전트만 다른 모델 사용
};

const agent = createDeepAgent({
  subagents: [researchAgent],
});

// 사용
await agent.invoke({
  messages: [{
    role: "user",
    content: "AI 윤리에 대해 조사해줘"
  }]
});
// → 에이전트가 자동으로 research-agent에 위임
```

### 5.3 파일시스템 활용

```typescript
const agent = createDeepAgent({
  tools: [webSearch],
});

await agent.invoke({
  messages: [{
    role: "user",
    content: "AI 뉴스를 검색하고 /research/ai_news.txt에 저장한 후, 주요 내용 3가지를 요약해줘"
  }]
});

// 에이전트 실행 과정:
// 1. webSearch("AI 뉴스") 실행 → 대량의 결과
// 2. write_file("/research/ai_news.txt", 검색결과) 실행
// 3. read_file("/research/ai_news.txt") 실행
// 4. 주요 내용 3가지 추출하여 사용자에게 답변
```

### 5.4 Backend 전환

```typescript
// 개발: 임시 저장 (StateBackend)
const devAgent = createDeepAgent({
  // backend 생략 → StateBackend 자동 사용
});

// 프로덕션: 영구 저장 (StoreBackend)
const prodAgent = createDeepAgent({
  backend: (config) => new StoreBackend(config),
  store: new PostgresStore(connectionString),
  checkpointer: new PostgresSaver(connectionString),
});

// 로컬 테스트: 실제 파일시스템
const testAgent = createDeepAgent({
  backend: (config) => new FilesystemBackend({
    rootDir: "./test-workspace"
  }),
});
```

---

## 참고 자료

- [LangChain JS 문서](https://docs.langchain.com/oss/javascript/langchain/)
- [LangGraph JS 문서](https://langchain-ai.github.io/langgraphjs/)
- [Anthropic Prompt Caching](https://docs.anthropic.com/claude/docs/prompt-caching)
- [ReAct 패턴 논문](https://arxiv.org/abs/2210.03629)
