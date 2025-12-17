import {
  createAgent,
  humanInTheLoopMiddleware,
  anthropicPromptCachingMiddleware,
  todoListMiddleware,
  summarizationMiddleware,
  type AgentMiddleware,
  type ReactAgent,
  type InterruptOnConfig,
} from "langchain";
import type { StructuredTool } from "@langchain/core/tools";
import type { BaseLanguageModel } from "@langchain/core/language_models/base";
import type {
  BaseCheckpointSaver,
  BaseStore,
} from "@langchain/langgraph-checkpoint";

import {
  createFilesystemMiddleware,
  createSubAgentMiddleware,
  createPatchToolCallsMiddleware,
  type SubAgent,
} from "./middleware/index.js";
import { StateBackend, type BackendProtocol } from "./backends/index.js";
import { InteropZodObject } from "@langchain/core/utils/types";
import { AnnotationRoot } from "@langchain/langgraph";
import { CompiledSubAgent } from "./middleware/subagents.js";

/**
 * Configuration parameters for creating a Deep Agent
 * Matches Python's create_deep_agent parameters
 */
export interface CreateDeepAgentParams<
  ContextSchema extends
    | AnnotationRoot<any>
    | InteropZodObject = AnnotationRoot<any>,
> {
  /** The model to use (model name string or LanguageModelLike instance). Defaults to claude-sonnet-4-5-20250929 */
  model?: BaseLanguageModel | string;
  /** Tools the agent should have access to */
  tools?: StructuredTool[];
  /** Custom system prompt for the agent. This will be combined with the base agent prompt */
  systemPrompt?: string;
  /** Custom middleware to apply after standard middleware */
  middleware?: AgentMiddleware[];
  /** List of subagent specifications for task delegation */
  subagents?: (SubAgent | CompiledSubAgent)[];
  /** Structured output response format for the agent */
  responseFormat?: any; // ResponseFormat type is complex, using any for now
  /** Optional schema for context (not persisted between invocations) */
  contextSchema?: ContextSchema;
  /** Optional checkpointer for persisting agent state between runs */
  checkpointer?: BaseCheckpointSaver | boolean;
  /** Optional store for persisting longterm memories */
  store?: BaseStore;
  /**
   * Optional backend for filesystem operations.
   * Can be either a backend instance or a factory function that creates one.
   * The factory receives a config object with state and store.
   */
  backend?:
    | BackendProtocol
    | ((config: { state: unknown; store?: BaseStore }) => BackendProtocol);
  /** Optional interrupt configuration mapping tool names to interrupt configs */
  interruptOn?: Record<string, boolean | InterruptOnConfig>;
  /** The name of the agent */
  name?: string;
}

const BASE_PROMPT = `In order to complete the objective that the user asks of you, you have access to a number of standard tools.`;

/**
 * Deep Agent 생성 함수 - 미들웨어 기반 아키텍처
 *
 * Claude Code와 유사한 "Deep Agent" 패턴을 구현합니다.
 * Deep Agent는 단순한 tool-calling agent를 넘어서 복잡한 작업을 해결할 수 있는 강력한 에이전트입니다.
 *
 * ## 핵심 구성 요소 (6개 미들웨어 스택):
 *
 * 1. **todoListMiddleware** (작업 분해 & 추적)
 *    - LangChain 제공: 복잡한 작업을 단계별로 분해하고 진행 상황 추적
 *    - write_todos 도구를 통해 에이전트가 TODO 리스트 생성/업데이트
 *
 * 2. **createFilesystemMiddleware** (컨텍스트 관리)
 *    - 가상 파일시스템 도구 제공: ls, read_file, write_file, edit_file, glob, grep
 *    - 대량의 컨텍스트를 메모리에 저장하여 컨텍스트 윈도우 오버플로우 방지
 *    - Backend 시스템을 통한 유연한 저장소 선택 (State/Store/Filesystem/Composite)
 *
 * 3. **createSubAgentMiddleware** (작업 위임)
 *    - task 도구를 통해 독립적인 서브에이전트 생성 가능
 *    - 컨텍스트 격리로 메인 에이전트의 컨텍스트 윈도우 보호
 *    - 병렬 실행으로 성능 최적화
 *
 * 4. **summarizationMiddleware** (대화 요약)
 *    - LangChain 제공: 토큰 제한(170K) 도달 시 대화 히스토리 자동 요약
 *    - 최근 6개 메시지 유지하고 나머지는 요약하여 컨텍스트 관리
 *
 * 5. **anthropicPromptCachingMiddleware** (프롬프트 캐싱)
 *    - LangChain 제공: Anthropic의 prompt caching 활성화로 성능 향상 및 비용 절감
 *    - 시스템 프롬프트와 도구 정의를 캐싱하여 반복 호출 최적화
 *
 * 6. **createPatchToolCallsMiddleware** (도구 호출 호환성)
 *    - 다양한 모델 제공자 간의 도구 호출 형식 차이를 패치
 *    - 일관된 도구 호출 인터페이스 제공
 *
 * ## 선택적 미들웨어:
 * - **humanInTheLoopMiddleware**: interruptOn 설정 시 활성화, 민감한 도구 호출 전 사용자 승인 요청
 *
 * ## LangChain/LangGraph 핵심 개념:
 * - **ReactAgent**: ReAct 패턴(Reasoning + Acting)을 따르는 에이전트
 *   - 추론 → 행동 → 관찰 → 추론... 반복하여 복잡한 작업 해결
 * - **Middleware**: 에이전트 실행의 모든 단계를 가로채서 커스터마이징
 *   - wrapModelCall: 모델 호출 전후에 프롬프트 수정, 로깅 등 수행
 *   - wrapToolCall: 도구 호출 전후에 검증, 오류 처리, 결과 변환 등 수행
 * - **Command**: LangGraph의 상태 업데이트 명령 객체
 *   - 상태를 직접 변경하지 않고 Command를 통해 immutable하게 업데이트
 *
 * @param params Configuration parameters for the agent
 * @returns ReactAgent instance ready for invocation
 */
export function createDeepAgent<
  ContextSchema extends
    | AnnotationRoot<any>
    | InteropZodObject = AnnotationRoot<any>,
>(
  params: CreateDeepAgentParams<ContextSchema> = {},
): ReactAgent<any, any, ContextSchema, any> {
  const {
    model = "claude-sonnet-4-5-20250929",
    tools = [],
    systemPrompt,
    middleware: customMiddleware = [],
    subagents = [],
    responseFormat,
    contextSchema,
    checkpointer,
    store,
    backend,
    interruptOn,
    name,
  } = params;

  // Combine system prompt with base prompt like Python implementation
  const finalSystemPrompt = systemPrompt
    ? `${systemPrompt}\n\n${BASE_PROMPT}`
    : BASE_PROMPT;

  // Create backend configuration for filesystem middleware
  // If no backend is provided, use a factory that creates a StateBackend
  const filesystemBackend = backend
    ? backend
    : (config: { state: unknown; store?: BaseStore }) =>
        new StateBackend(config);

  // ============================================================================
  // 미들웨어 스택 구성 (메인 에이전트)
  // ============================================================================
  // 미들웨어는 순서대로 적용되며, 각각이 에이전트의 동작을 확장합니다.
  // 중요: 서브에이전트도 동일한 미들웨어 스택을 사용하여 일관된 기능 제공
  const middleware: AgentMiddleware[] = [
    // -------------------------------------------------------------------------
    // 1. TODO 관리 미들웨어 (작업 계획 & 추적)
    // -------------------------------------------------------------------------
    // - write_todos 도구 제공: 에이전트가 작업을 단계별로 분해하고 진행 상황 추적
    // - Claude Code의 TODO 리스트 기능과 동일한 패턴
    // - 복잡한 작업을 여러 단계로 나누어 체계적으로 해결
    todoListMiddleware(),

    // -------------------------------------------------------------------------
    // 2. 파일시스템 미들웨어 (컨텍스트 관리)
    // -------------------------------------------------------------------------
    // - 6개 파일 도구 제공: ls, read_file, write_file, edit_file, glob, grep
    // - 대량의 데이터를 파일로 저장하여 컨텍스트 윈도우 절약
    // - 예: 웹 검색 결과를 파일에 저장 → 필요시에만 읽기
    // - Backend 선택 가능:
    //   * StateBackend: 세션 내 임시 저장 (기본값)
    //   * StoreBackend: LangGraph Store 사용, 대화간 지속
    //   * FilesystemBackend: 실제 파일시스템에 저장
    //   * CompositeBackend: 여러 백엔드 결합
    createFilesystemMiddleware({ backend: filesystemBackend }),

    // -------------------------------------------------------------------------
    // 3. 서브에이전트 미들웨어 (작업 위임)
    // -------------------------------------------------------------------------
    // - task 도구 제공: 독립적인 서브에이전트에 작업 위임
    // - 컨텍스트 격리: 각 서브에이전트는 독립적인 메시지 히스토리 유지
    // - 병렬 실행: 여러 서브에이전트를 동시에 실행하여 성능 향상
    // - 예: 3명의 선수를 동시에 리서치하여 결과를 종합
    createSubAgentMiddleware({
      defaultModel: model,
      defaultTools: tools,
      // 서브에이전트도 동일한 미들웨어 스택 사용 (재귀적 구조)
      // 이를 통해 서브에이전트도 TODO, 파일시스템, 요약 등 모든 기능 사용 가능
      defaultMiddleware: [
        todoListMiddleware(), // 서브에이전트도 TODO 관리 가능
        createFilesystemMiddleware({ backend: filesystemBackend }), // 서브에이전트도 파일 접근 가능
        // 서브에이전트의 대화가 길어지면 자동 요약 (170K 토큰 제한)
        summarizationMiddleware({
          model,
          trigger: { tokens: 170_000 }, // 토큰 임계값
          keep: { messages: 6 }, // 최근 6개 메시지는 유지
        }),
        // Anthropic 모델 사용 시 프롬프트 캐싱 활성화
        anthropicPromptCachingMiddleware({
          unsupportedModelBehavior: "ignore", // 다른 모델에서는 무시
        }),
        createPatchToolCallsMiddleware(), // 도구 호출 호환성 패치
      ],
      defaultInterruptOn: interruptOn, // 서브에이전트의 HITL 설정
      subagents, // 커스텀 서브에이전트 정의
      generalPurposeAgent: true, // 범용 서브에이전트 자동 생성
    }),

    // -------------------------------------------------------------------------
    // 4. 대화 요약 미들웨어 (메인 에이전트용)
    // -------------------------------------------------------------------------
    // - 메인 에이전트의 대화가 170K 토큰에 도달하면 자동 요약
    // - 최근 6개 메시지는 유지하고 이전 대화는 요약하여 컨텍스트 관리
    // - 장시간 대화에서도 컨텍스트 오버플로우 방지
    summarizationMiddleware({
      model,
      trigger: { tokens: 170_000 },
      keep: { messages: 6 },
    }),

    // -------------------------------------------------------------------------
    // 5. Anthropic 프롬프트 캐싱 미들웨어
    // -------------------------------------------------------------------------
    // - Anthropic 모델의 prompt caching 기능 활성화
    // - 시스템 프롬프트와 도구 정의를 캐싱하여:
    //   * 응답 속도 향상 (캐시 히트 시 즉시 응답)
    //   * API 비용 절감 (캐시된 토큰은 비용 90% 절감)
    // - 다른 모델에서는 자동으로 무시됨
    anthropicPromptCachingMiddleware({
      unsupportedModelBehavior: "ignore",
    }),

    // -------------------------------------------------------------------------
    // 6. 도구 호출 패치 미들웨어
    // -------------------------------------------------------------------------
    // - 다양한 모델 제공자(Anthropic, OpenAI, etc.) 간의 도구 호출 형식 차이 처리
    // - 일관된 도구 호출 인터페이스 제공으로 모델 전환 시 호환성 보장
    createPatchToolCallsMiddleware(),
  ];

  // -------------------------------------------------------------------------
  // 7. Human-in-the-Loop 미들웨어 (선택적)
  // -------------------------------------------------------------------------
  // - interruptOn 설정이 제공된 경우에만 활성화
  // - 민감한 도구 호출 전에 사용자의 승인을 요구
  // - 예: { write_file: true } → write_file 도구 실행 전 승인 필요
  // - LangGraph의 interrupt 기능과 checkpointer를 사용하여 구현
  //   * 도구 호출 직전에 그래프 실행을 중단
  //   * 사용자 승인 후 재개 (approve/edit/reject 선택 가능)
  if (interruptOn) {
    middleware.push(humanInTheLoopMiddleware({ interruptOn }));
  }

  // -------------------------------------------------------------------------
  // 8. 커스텀 미들웨어 (마지막에 추가)
  // -------------------------------------------------------------------------
  // - 사용자 정의 미들웨어는 모든 내장 미들웨어 다음에 적용
  // - 이를 통해 사용자가 기본 동작을 오버라이드하거나 확장 가능
  middleware.push(...customMiddleware);

  // ============================================================================
  // ReactAgent 생성 및 반환
  // ============================================================================
  // LangChain의 createAgent를 호출하여 최종 에이전트 생성
  // - 모든 미들웨어가 적용된 완전한 Deep Agent 반환
  // - ReAct 패턴 기반: 추론(Reasoning) → 행동(Acting) 반복
  // - LangGraph 기반 그래프 런타임으로 구동
  return createAgent({
    model, // LLM 모델 (기본: claude-sonnet-4-5-20250929)
    systemPrompt: finalSystemPrompt, // 시스템 프롬프트 (사용자 프롬프트 + 기본 프롬프트)
    tools, // 사용자 정의 도구 (파일시스템, TODO, task 도구는 미들웨어에서 자동 추가)
    middleware, // 완전히 구성된 미들웨어 스택
    responseFormat, // 구조화된 출력 형식 (선택적)
    contextSchema, // 컨텍스트 스키마 (선택적, 추가 상태 필드 정의)
    checkpointer, // 체크포인터 (대화 상태 저장, HITL에 필수)
    store, // Store (대화 간 장기 메모리, StoreBackend 사용 시 필요)
    name, // 에이전트 이름 (선택적)
  });
}
